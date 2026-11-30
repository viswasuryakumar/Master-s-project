"""Continuous learning with human-in-the-loop feedback on real BGL (CPU only).

  .venv/bin/python -m streaming.continuous                 # benchmark: frozen vs. feedback updates over 7 months of BGL
  .venv/bin/python -m streaming.continuous --interactive   # live terminal demo: you confirm/reject alarms and watch history update

Why test this?
  BGL spans ~7 months and drifts: new message types appear over time. A frozen model trained on the
  early period misses new failure modes or raises stale false alarms.

Modes compared in the benchmark (initial fit on first 25% of messages, then 15 chronological blocks):
  frozen           trained once on the first 25%, never updated
  alarm_feedback   only windows that raised an alarm get confirmed labels (realistic: engineers review alerts)
  alarm+audit_2pct alarm feedback plus 2% random audit of quiet windows (catches missed alerts)

Both the detector (HistGradientBoosting) and the retrieval history (line-level alert rates) are updated
after each block using only labels collected up to that point.
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import precision_recall_curve

from streaming.bgl_real import CACHE, LOG, TOPK, featurize, scores
from streaming.drain import DrainLite
from streaming.rag.schema import parse_bgl_line

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "bgl_continuous_results.json")
W = 20
GROUPS = ["templates", "severity", "numeric"]


def stack(F):
    return np.hstack([F[g] for g in GROUPS])


def best_threshold(y, p):
    if y.min() == y.max():
        return 0.5
    pr, rc, th = precision_recall_curve(y, p)
    f = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-9)
    return float(th[np.argmax(f)])


def retrieval_top1(prior, tid_mat, y_mat, rng):
    hard = (y_mat.sum(1) >= 1) & (y_mat.mean(1) <= 0.25)
    if not hard.any():
        return None, 0
    pr = prior[tid_mat[hard]] + rng.rand(int(hard.sum()), W) * 1e-6
    pick = pr.argmax(1)
    hits = y_mat[hard][np.arange(int(hard.sum())), pick]
    return float(hits.mean()), int(hard.sum())


def benchmark():
    d = dict(np.load(CACHE))
    N = len(d["tid"])
    V = len(d["templates"]) + 1
    d["ntpl"], d["nlev"] = V, len(d["levels"])
    rng = np.random.RandomState(42)

    # Contiguous non-overlapping windows across the entire log
    starts = np.arange(0, N - W, W)
    init_end = int(len(starts) * 0.25)
    fit_end = int(init_end * 0.8)

    top = np.argsort(-np.bincount(d["tid"][:starts[fit_end]], minlength=V))[:TOPK]
    F_all, y_all, _ = featurize(d, starts, W, top)
    X_all = stack(F_all)
    tid_all = d["tid"][starts[:, None] + np.arange(W)[None, :]]
    yl_all = d["y"][starts[:, None] + np.arange(W)[None, :]]

    # Initial fit (0-20%) + threshold tune (20-25%)
    X_fit, y_fit = X_all[:fit_end], y_all[:fit_end]
    X_val, y_val = X_all[fit_end:init_end], y_all[fit_end:init_end]
    base_model = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, random_state=42).fit(X_fit, y_fit)
    base_thr = best_threshold(y_val, base_model.predict_proba(X_val)[:, 1])

    # Initial retrieval counts from 0-25%
    msg_split = int(starts[init_end])
    base_cnt = np.bincount(d["tid"][:msg_split], minlength=V).astype(float)
    base_alr = np.bincount(d["tid"][:msg_split][d["y"][:msg_split] == 1], minlength=V).astype(float)

    n_blocks = 12
    stream_idx = np.array_split(np.arange(init_end, len(starts)), n_blocks)

    results = {}
    for mode in ("frozen", "alarm_feedback", "alarm+audit_2pct"):
        model, thr = base_model, base_thr
        X_buf, y_buf = [X_all[:init_end]], [y_all[:init_end]]
        cnt, alr = base_cnt.copy(), base_alr.copy()
        preds_all, truths_all, loc_hits, loc_n = [], [], [], []
        labels_used = 0
        block_rows = []

        for bi, bidx in enumerate(stream_idx, 1):
            Xb, yb = X_all[bidx], y_all[bidx]
            pb = model.predict_proba(Xb)[:, 1]
            flag = (pb >= thr).astype(int)
            preds_all.append(flag)
            truths_all.append(yb)

            g = alr.sum() / max(cnt.sum(), 1.0)
            prior = (alr + 2 * g) / (cnt + 2)
            hit, nh = retrieval_top1(prior, tid_all[bidx], yl_all[bidx], rng)
            if hit is not None:
                loc_hits.append(hit * nh)
                loc_n.append(nh)

            sc = scores(yb, flag)
            block_rows.append({"block": bi, "f1": round(sc["f1"], 3), "precision": round(sc["precision"], 3),
                               "recall": round(sc["recall"], 3), "loc_top1_hard": round(hit, 3) if hit is not None else None})

            if mode == "frozen":
                continue

            # Collect human-confirmed labels for this block
            review = flag == 1
            if mode == "alarm+audit_2pct":
                review = review | ((flag == 0) & (rng.rand(len(bidx)) < 0.02))
            if review.any():
                r_idx = bidx[review]
                labels_used += int(review.sum())
                X_buf.append(X_all[r_idx])
                y_buf.append(y_all[r_idx])
                # Update retrieval counts with line-level confirmations from reviewed windows
                np.add.at(cnt, tid_all[r_idx].ravel(), 1.0)
                mask = (yl_all[r_idx] == 1).ravel()
                np.add.at(alr, tid_all[r_idx].ravel()[mask], 1.0)

                # Periodically refit on sliding buffer (cap at last 120k windows to stay fast)
                Xc = np.vstack(X_buf)[-120000:]
                yc = np.concatenate(y_buf)[-120000:]
                if yc.min() != yc.max():
                    model = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, random_state=42).fit(Xc, yc)

        y_cat = np.concatenate(truths_all)
        p_cat = np.concatenate(preds_all)
        overall = scores(y_cat, p_cat)
        overall["loc_top1_hard"] = float(sum(loc_hits) / max(1, sum(loc_n)))
        overall["reviewed_windows"] = labels_used
        overall["total_stream_windows"] = int(len(y_cat))
        overall["review_fraction"] = float(labels_used / len(y_cat))
        overall["per_block"] = block_rows
        results[mode] = overall
        print(f"{mode:18s} F1={overall['f1']:.3f} P={overall['precision']:.3f} R={overall['recall']:.3f} "
              f"loc_top1(hard)={overall['loc_top1_hard']:.3f} reviewed={labels_used}/{len(y_cat)} ({overall['review_fraction']:.1%})")

    with open(OUT, "w") as f:
        json.dump(results, f, indent=1)
    print("wrote", OUT)


def interactive(max_windows=40):
    """Interactive terminal loop: confirm or reject alarms live and watch the model & retrieval prior update."""
    d = dict(np.load(CACHE))
    N = len(d["tid"])
    split = int(N * 0.7)
    cut = int(split * 0.8)
    V = len(d["templates"]) + 1
    d["ntpl"], d["nlev"] = V, len(d["levels"])
    rng = np.random.RandomState(0)

    starts = np.arange(0, cut - W, W)
    starts = rng.choice(starts, min(40000, len(starts)), replace=False)
    top = np.argsort(-np.bincount(d["tid"][:cut], minlength=V))[:TOPK]
    Ff, yf, _ = featurize(d, starts, W, top)
    val_st = np.arange(cut, split - W, W)
    Fv, yv, _ = featurize(d, val_st[:20000], W, top)

    X_buf, y_buf = [stack(Ff)], [yf]
    model = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, random_state=0).fit(X_buf[0], y_buf[0])
    thr = best_threshold(yv, model.predict_proba(stack(Fv))[:, 1])

    cnt = np.bincount(d["tid"][:split], minlength=V).astype(float)
    alr = np.bincount(d["tid"][:split][d["y"][:split] == 1], minlength=V).astype(float)

    drain = DrainLite()
    levels = {n: i for i, n in enumerate(d["levels"])}
    first_alert = int(np.argmax(d["y"][split:] == 1)) + split
    start_at = max(split, first_alert - 60)

    print(f"Ready. Streaming from unseen period (threshold={thr:.4f}). Press y/n when an alarm fires.\n")
    buf, kept, win_no = [], 0, 0
    with open(LOG, encoding="latin-1") as f:
        for raw in f:
            rec = parse_bgl_line(raw)
            if rec is None:
                continue
            i, kept = kept, kept + 1
            cid = drain.add(rec["text"])
            if i < start_at:
                continue
            buf.append((cid, levels.get(rec["level"], 0), 0, rec["ts"], int(rec["alert"]), rec["text"]))
            if len(buf) < W:
                continue
            win_no += 1
            if win_no > max_windows:
                break
            w = {k: np.array([b[j] for b in buf]) for k, j in (("tid", 0), ("lvl", 1), ("node", 2), ("ts", 3), ("y", 4))}
            w.update(kw=d["kw"], ntpl=V, nlev=d["nlev"])
            Fw, yw, _ = featurize(w, np.array([0]), W, top)
            Xw = stack(Fw)
            prob = float(model.predict_proba(Xw)[0, 1])
            g = alr.sum() / max(cnt.sum(), 1.0)
            prior = (alr + 2 * g) / (cnt + 2)
            if prob >= thr:
                top_line = int(np.argmax(prior[w["tid"]]))
                print(f"\n[ALARM] window {win_no} score={prob:.3f} (BGL tag says: {'ALERT' if yw[0] else 'normal'})")
                print(f"  top suspect [L{top_line + 1}] (past rate {prior[w['tid'][top_line]]:.0%}): {buf[top_line][5][:100]}")
                ans = input("  Confirm real alert? [y = yes / n = false alarm / enter = skip]: ").strip().lower()
                if ans in ("y", "n"):
                    label = 1 if ans == "y" else 0
                    X_buf.append(Xw)
                    y_buf.append(np.array([label]))
                    np.add.at(cnt, w["tid"], 1.0)
                    if label == 1:
                        alr[w["tid"][top_line]] += 1.0
                    Xc, yc = np.vstack(X_buf)[-50000:], np.concatenate(y_buf)[-50000:]
                    model = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, random_state=0).fit(Xc, yc)
                    print(f"  -> updated retrieval history and retrained detector on {len(yc):,} windows.")
            else:
                print(f"  ok    window {win_no:2d} score={prob:.3f}")
            buf = []


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--windows", type=int, default=40)
    args = ap.parse_args()
    if args.interactive:
        interactive(args.windows)
    else:
        benchmark()
