"""Can we raise recall on real BGL without more data? (CPU only)

  .venv/bin/python -m streaming.bgl_recall -> docs/bgl_recall_results.json

Protocol: contiguous non-overlapping windows. Train period = first 70% of messages; of that, the
first 80% fits the model and the LAST 20% (chronologically later) tunes the alarm threshold.
Test = final 30%, untouched. Identity features are dropped (they hurt in earlier experiments).
Variants:
  rf_t05            RF, threshold 0.5 (earlier setup)
  rf_tuned          RF, threshold tuned on the validation slice for max F1
  rf_bal_tuned      RF with class_weight=balanced, tuned threshold
  hgb_tuned         HistGradientBoosting, tuned threshold
  rf_ctx_tuned      RF + previous-window context (previous template mix, change from it)
  hgb_ctx_tuned     HistGradientBoosting + context
Also reports recall at a fixed false-alarm budget (5% of quiet windows flagged).
"""
import json
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import precision_recall_curve

from streaming.bgl_real import CACHE, TOPK, TRAIN_FRAC, featurize, scores

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "bgl_recall_results.json")
WINDOWS, SEEDS = [20], [42, 1, 2]
BASE = ["severity", "templates", "numeric"]


def contiguous(lo, hi, W, offset):
    return np.arange(lo + offset, hi - W, W)


def with_context(F):
    t = F["templates"]
    prev = np.vstack([np.zeros((1, t.shape[1]), t.dtype), t[:-1]])
    sev = F["severity"]
    prev_sev = np.vstack([np.zeros((1, sev.shape[1]), sev.dtype), sev[:-1]])
    G = dict(F)
    G["ctx"] = np.hstack([prev[:, :-2], t[:, :-2] - prev[:, :-2], prev_sev, sev - prev_sev])
    return G


def X(F, extra=()):
    return np.hstack([F[g] for g in BASE + list(extra)])


def best_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-9)
    return float(th[np.argmax(f)])


def recall_at_fa(y, p, fa=0.05):
    thr = np.quantile(p[y == 0], 1 - fa)
    flag = p > thr
    return float(flag[y == 1].mean())


def main():
    d = dict(np.load(CACHE))
    N = len(d["tid"])
    split = int(N * TRAIN_FRAC)
    cut = int(split * 0.8)
    res = {}
    for W in WINDOWS:
        for seed in SEEDS:
            off = seed % W
            counts = np.bincount(d["tid"][:cut], minlength=int(d["tid"].max()) + 1)
            top = np.argsort(-counts)[:TOPK]
            sets = {}
            for name, (lo, hi) in {"fit": (0, cut), "val": (cut, split), "test": (split, N)}.items():
                F, y, _ = featurize(d, contiguous(lo, hi, W, off), W, top)
                sets[name] = (with_context(F), y)
            (Ff, yf), (Fv, yv), (Ft, yt) = sets["fit"], sets["val"], sets["test"]
            variants = {
                "rf_t05": (lambda: RandomForestClassifier(100, min_samples_leaf=3, n_jobs=-1, random_state=seed), (), False),
                "rf_tuned": (lambda: RandomForestClassifier(100, min_samples_leaf=3, n_jobs=-1, random_state=seed), (), True),
                "rf_bal_tuned": (lambda: RandomForestClassifier(100, min_samples_leaf=3, n_jobs=-1, random_state=seed, class_weight="balanced"), (), True),
                "hgb_tuned": (lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed), (), True),
                "rf_ctx_tuned": (lambda: RandomForestClassifier(100, min_samples_leaf=3, n_jobs=-1, random_state=seed), ("ctx",), True),
                "hgb_ctx_tuned": (lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed), ("ctx",), True),
            }
            r = {"test_windows": int(len(yt)), "test_alert_rate": float(yt.mean())}
            for name, (mk, extra, tune) in variants.items():
                m = mk().fit(X(Ff, extra), yf)
                pv, pt = m.predict_proba(X(Fv, extra))[:, 1], m.predict_proba(X(Ft, extra))[:, 1]
                thr = best_threshold(yv, pv) if tune else 0.5
                r[name] = {**scores(yt, (pt >= thr).astype(int)), "threshold": thr,
                           "recall_at_5pct_false_alarms": recall_at_fa(yt, pt)}
            res.setdefault(str(W), {})[str(seed)] = r
            print(f"W={W} seed={seed}: " + "  ".join(
                f"{k}: F1={v['f1']:.3f} P={v['precision']:.2f} R={v['recall']:.2f}" for k, v in r.items() if isinstance(v, dict)), flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
    names = [k for k in next(iter(next(iter(res.values())).values())) if isinstance(next(iter(next(iter(res.values())).values()))[k], dict)]
    print("\nmean over seeds: F1 / precision / recall / recall@5%FA")
    for W in res:
        print("W =", W)
        for n in names:
            f = lambda k: np.mean([res[W][s][n][k] for s in res[W]])
            print(f"  {n:14s} F1={f('f1'):.3f} P={f('precision'):.3f} R={f('recall'):.3f} R@5%FA={f('recall_at_5pct_false_alarms'):.3f}")


if __name__ == "__main__":
    sys.exit(main())
