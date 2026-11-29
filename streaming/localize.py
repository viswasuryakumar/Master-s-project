"""Which log line is responsible? A validation benchmark on real BGL (CPU only).

  .venv/bin/python -m streaming.localize -> docs/bgl_localize_results.json

Ground truth: BGL tags each ALERT line itself. In a window that contains alert lines, the 'responsible'
lines are the alert-tagged ones. NOTE: this measures finding the labelled alert symptom, not a proven
root cause that may have occurred earlier. BGL labels are also assigned by message type, so
type-based scorers benefit from how the labels were made.

Scorers (higher score = more likely responsible), all use ONLY the training period (first 70%):
  random         random line
  last_line      the last line of the window
  keyword        weighted error words in the message template (the current rule-style baseline)
  rarest         rarest message type in training (surprise)
  retrieval      share of training occurrences of this message type that were alerts (smoothed);
                 unseen types get the global alert rate
  retrieval+rare retrieval, ties broken by rarity
Ties are broken randomly (except retrieval+rare) so no scorer profits from line position.

Metrics on test-period windows of 20 messages containing >=1 alert line: top-1 hit, top-3 hit, MRR of the
first alert line. 'Hard' subset: alert lines are <=25% of the window (>=75% normal context).

Faithfulness test (uses the streaming detector: templates+severity+numeric, gradient boosting, threshold
tuned on a later slice of the training period): among test windows the detector flags, neutralise the
chosen line (replace it by a typical INFO message) and see whether the alarm disappears ('flip rate');
and 'sufficiency': neutralise every other line and see whether the alarm remains.
"""
import json
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import precision_recall_curve

from streaming.bgl_real import CACHE, TOPK, TRAIN_FRAC, featurize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "bgl_localize_results.json")
W, SEEDS, N_WIN, N_FIT, N_VAL = 20, [42, 1, 2], 30000, 120000, 80000
GROUPS = ["templates", "severity", "numeric"]
METHODS = ["random", "last_line", "keyword", "rarest", "retrieval", "retrieval+rare"]


def best_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-9)
    return float(th[np.argmax(f)])


def scores_matrix(method, t, kw, prior, rare, rng):
    n = t.shape[0]
    noise = rng.rand(n, W) * 1e-6
    if method == "random":
        return rng.rand(n, W)
    if method == "last_line":
        return np.tile(np.arange(W, dtype=float), (n, 1))
    if method == "keyword":
        return kw[t].astype(float) + noise
    if method == "rarest":
        return rare[t] + noise
    if method == "retrieval":
        return prior[t] + noise
    if method == "retrieval+rare":
        return prior[t] + 1e-3 * rare[t] / rare.max() + noise * 1e-3
    raise ValueError(method)


def loc_metrics(S, yl):
    order = np.argsort(-S, axis=1)
    ranked = np.take_along_axis(yl, order, axis=1)
    first = ranked.argmax(1)
    return {"top1": float(ranked[:, 0].mean()), "top3": float(ranked[:, :3].max(1).mean()),
            "mrr": float((1.0 / (first + 1)).mean())}, order


def window_dict(d, tid, lvl, node, ts, y):
    return {"tid": tid.ravel(), "lvl": lvl.ravel(), "node": node.ravel(), "ts": ts.ravel(), "y": y.ravel(),
            "kw": d["kw"], "ntpl": d["ntpl"], "nlev": d["nlev"]}


def predict(model, d, tid, lvl, node, ts, y, top):
    n = tid.shape[0]
    wd = window_dict(d, tid, lvl, node, ts, y)
    F, _, _ = featurize(wd, np.arange(n) * W, W, top)
    return model.predict_proba(np.hstack([F[g] for g in GROUPS]))[:, 1]


def main():
    d = dict(np.load(CACHE))
    N = len(d["tid"])
    split, cut = int(N * TRAIN_FRAC), int(N * TRAIN_FRAC * 0.8)
    d["ntpl"], d["nlev"] = len(d["templates"]) + 1, len(d["levels"])
    V = d["ntpl"]
    # retrieval index = training period only
    cnt = np.bincount(d["tid"][:split], minlength=V).astype(float)
    alr = np.bincount(d["tid"][:split][d["y"][:split] == 1], minlength=V).astype(float)
    g = alr.sum() / cnt.sum()
    prior = (alr + g * 2) / (cnt + 2)
    rare = -np.log((cnt + 1) / (cnt.sum() + V))
    # neutral message: most frequent never-alert type seen in training with level INFO
    info = int(list(d["levels"]).index("INFO"))
    cand = np.argsort(-cnt)
    neutral = int(next(c for c in cand if alr[c] == 0 and cnt[c] > 0))
    res = {}
    for seed in SEEDS:
        rng = np.random.RandomState(seed)
        # detector
        top = np.argsort(-np.bincount(d["tid"][:cut], minlength=V))[:TOPK]
        def sample(lo, hi, n):
            st = np.arange(lo + rng.randint(W), hi - W, W)
            return rng.choice(st, min(n, len(st)), replace=False)
        Ff, yf, _ = featurize(d, sample(0, cut, N_FIT), W, top)
        Fv, yv, _ = featurize(d, sample(cut, split, N_VAL), W, top)
        stk = lambda F: np.hstack([F[k] for k in GROUPS])
        model = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, random_state=seed).fit(stk(Ff), yf)
        thr = best_threshold(yv, model.predict_proba(stk(Fv))[:, 1])
        # test windows with >=1 alert line
        starts = sample(split, N, 10 * N_WIN)
        idx = starts[:, None] + np.arange(W)[None, :]
        yl = d["y"][idx]
        keep = yl.sum(1) >= 1
        starts, idx, yl = starts[keep][:N_WIN], idx[keep][:N_WIN], yl[keep][:N_WIN]
        t, lvl, node, ts = d["tid"][idx], d["lvl"][idx], d["node"][idx], d["ts"][idx]
        frac = yl.mean(1)
        hard = frac <= 0.25
        p0 = predict(model, d, t, lvl, node, ts, yl, top)
        flagged = p0 >= thr
        r = {"alert_windows": int(len(yl)), "hard_windows": int(hard.sum()),
             "detector_flag_rate_on_alert_windows": float(flagged.mean()),
             "mean_alert_fraction": float(frac.mean()), "hard_mean_alert_fraction": float(frac[hard].mean())}
        for m in METHODS:
            S = scores_matrix(m, t, d["kw"], prior, rare, rng)
            all_m, order = loc_metrics(S, yl)
            hard_m, _ = loc_metrics(S[hard], yl[hard])
            top1 = order[:, 0]
            rows = np.arange(len(top1))
            # deletion: neutralise the chosen line
            t2, l2 = t.copy(), lvl.copy()
            t2[rows, top1], l2[rows, top1] = neutral, info
            p_del = predict(model, d, t2, l2, node, ts, yl, top)
            # sufficiency: neutralise all other lines
            t3, l3 = np.full_like(t, neutral), np.full_like(lvl, info)
            t3[rows, top1], l3[rows, top1] = t[rows, top1], lvl[rows, top1]
            p_suf = predict(model, d, t3, l3, node, ts, yl, top)
            fl = flagged
            flh = flagged & hard
            r[m] = {"all": all_m, "hard": hard_m,
                    "chosen_is_alert_line_hit_in_flagged": float(yl[rows, top1][fl].mean()),
                    "deletion_flip_rate": float((p_del[fl] < thr).mean()),
                    "deletion_mean_score_drop": float((p0[fl] - p_del[fl]).mean()),
                    "deletion_flip_rate_hard": float((p_del[flh] < thr).mean()),
                    "deletion_mean_score_drop_hard": float((p0[flh] - p_del[flh]).mean()),
                    "n_flagged_hard": int(flh.sum()),
                    "sufficiency_keep_rate": float((p_suf[fl] >= thr).mean())}
        # oracle: delete the true alert line (first alert line in each hard flagged window)
        flh = flagged & hard
        orow = np.flatnonzero(flh)
        tru = yl[orow].argmax(1)
        t2, l2 = t[orow].copy(), lvl[orow].copy()
        t2[np.arange(len(orow)), tru], l2[np.arange(len(orow)), tru] = neutral, info
        p_or = predict(model, d, t2, l2, node[orow], ts[orow], yl[orow], top)
        r["oracle"] = {"deletion_flip_rate_hard": float((p_or < thr).mean()),
                       "deletion_mean_score_drop_hard": float((p0[orow] - p_or).mean())}
        res[str(seed)] = r
        print(seed, {m: (round(r[m]["all"]["top1"], 3), round(r[m]["hard"]["top1"], 3), round(r[m]["deletion_flip_rate"], 3)) for m in METHODS}, flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
    print("\nmean over seeds (alert windows / hard subset)")
    any_r = res[str(SEEDS[0])]
    print({k: round(np.mean([res[s][k] for s in res]), 3) for k in ("alert_windows", "hard_windows", "detector_flag_rate_on_alert_windows", "mean_alert_fraction", "hard_mean_alert_fraction")})
    print(f"{'method':16s} top1(all) top3(all) mrr(all) | top1(hard) top3(hard) mrr(hard) | flip  scoreDrop  suffKeep")
    for m in METHODS:
        f = lambda sub, k: np.mean([res[s][m][sub][k] for s in res])
        h = lambda k: np.mean([res[s][m][k] for s in res])
        print(f"{m:16s} {f('all','top1'):.3f}    {f('all','top3'):.3f}    {f('all','mrr'):.3f}   | {f('hard','top1'):.3f}     {f('hard','top3'):.3f}     {f('hard','mrr'):.3f}    | {h('deletion_flip_rate'):.3f} {h('deletion_mean_score_drop'):.3f}    {h('sufficiency_keep_rate'):.3f}")
    print("\nfaithfulness on HARD flagged windows (delete the chosen line): flip rate / mean score drop")
    for m in METHODS:
        h = lambda k: np.mean([res[s][m][k] for s in res])
        print(f"  {m:16s} flip={h('deletion_flip_rate_hard'):.3f} drop={h('deletion_mean_score_drop_hard'):.3f} (n flagged hard per seed ~{h('n_flagged_hard'):.0f})")
    o = lambda k: np.mean([res[s]['oracle'][k] for s in res])
    print(f"  {'oracle(true line)':16s} flip={o('deletion_flip_rate_hard'):.3f} drop={o('deletion_mean_score_drop_hard'):.3f}")


if __name__ == "__main__":
    sys.exit(main())
