"""Streaming demo: online parse -> sliding-window features -> stage 1 (cheap model) -> stage 2 (rule-based explainer).

Replays BGL lines that come AFTER the training period through the pipeline one message at a time,
as a live tail would. Stage 2 is a rule-based explainer that lists the most frequent message types
of a flagged window and the error keywords they contain. The point of the two stages is cost:
stage 2 only sees the windows stage 1 flags.

  .venv/bin/python -m streaming.live [--messages 300000] [--window 20] [--threshold 0.5]
"""
import argparse
import json
import os
import time
from collections import Counter, deque

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from streaming.bgl_real import (CACHE, KEYWORDS, LOG, TOPK, TRAIN_FRAC, featurize, kw_score,
                                stack, windows_idx)
from streaming.drain import DrainLite

GROUPS = ["identity", "severity", "templates", "numeric"]


def explain_window(window_templates):
    """Explain a flagged window with simple rules.

    Takes the message-type texts of a flagged window, finds the two most frequent, and lists which
    error keywords they contain.

    Args:
        window_templates: list of message-type texts, one per message in the window.

    Returns:
        Dict with 'top_templates' (the two most frequent types) and 'keyword_hits' (error words in them).
    """
    top = Counter(window_templates).most_common(2)
    hits = sorted({k for t, _ in top for k in KEYWORDS if k in t.lower()})
    return {"top_templates": [t for t, _ in top], "keyword_hits": hits}


def main():
    """Replay messages after the training period through a two-stage pipeline.

    Steps: train the stage-1 detector on training windows; warm up the online message parser; stream
    the unseen messages and make one decision per window; windows flagged by stage 1 go to
    stage 2 (the rule-based explainer); finally print and save how many windows were flagged and how
    accurate the flags were (docs/bgl_live_demo.json).

    Command-line options: --messages, --window and --threshold.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--messages", type=int, default=300000)
    ap.add_argument("--window", type=int, default=20)
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()
    W = a.window

    # Load data and train stage 1 on the training period.
    d = dict(np.load(CACHE))
    N = len(d["tid"])
    split = int(N * TRAIN_FRAC)
    d["ntpl"], d["nlev"] = len(d["templates"]) + 1, len(d["levels"])
    rng = np.random.RandomState(0)
    counts = np.bincount(d["tid"][:split], minlength=d["ntpl"])
    top = np.argsort(-counts)[:TOPK]
    tr = windows_idx(0, split, W, 60000, rng)
    F, y, _ = featurize(d, tr, W, top)
    model = RandomForestClassifier(100, min_samples_leaf=3, n_jobs=-1, random_state=0).fit(stack(F, GROUPS), y)
    print(f"stage 1 trained on {len(y)} windows (alert rate {y.mean():.3f})")

    # warm the online template miner on the training period so template ids match the model
    # Warm up the online parser on the training period so message-type ids match the model.
    drain, nodes, levels = DrainLite(), {}, {}
    names = list(d["levels"])
    levels = {n: i for i, n in enumerate(names)}
    buf = deque(maxlen=W)
    n_win = n_flag = tp = fp = fn = 0
    t_stage1 = 0.0
    stage2_calls = []
    # node ids: rebuild the same mapping (first-seen order) while warming
    t0 = time.time()
    kept = 0                      # index over parsed messages, same as the training split index
    # Stream the unseen messages with one decision per window.
    with open(LOG, encoding="latin-1") as f:
        for line in f:
            p = line.split(None, 9)
            if len(p) < 10:
                continue
            i = kept
            kept += 1
            cid = drain.add(p[9].strip())
            node = nodes.setdefault(p[3], len(nodes))
            lv = levels.get(p[8], 0)
            if i < split:
                continue
            if i == split:
                print(f"warm-up done in {time.time()-t0:.0f}s; streaming {a.messages} messages, W={W}")
            if i - split >= a.messages:
                break
            ts = int(p[1]) + int(p[4][-6:]) / 1e6
            buf.append((cid, lv, node, ts, 0 if p[0] == "-" else 1, p[9].strip()))
            if len(buf) < W or (i - split) % W:          # one decision per W messages
                continue
            w = {k: np.array([b[j] for b in buf]) for k, j in
                 (("tid", 0), ("lvl", 1), ("node", 2), ("ts", 3), ("y", 4))}
            w["kw"] = d["kw"]
            w["ntpl"], w["nlev"] = d["ntpl"], d["nlev"]
            ts0 = time.perf_counter()
            Fw, yw, _ = featurize(w, np.array([0]), W, top)
            prob = model.predict_proba(stack(Fw, GROUPS))[0, 1] if True else 0
            t_stage1 += time.perf_counter() - ts0
            n_win += 1
            # Stage 1 flags a window; flagged windows are passed to stage 2 (the rule-based explainer).
            flagged = prob >= a.threshold
            n_flag += flagged
            tp += flagged and yw[0] == 1
            fp += flagged and yw[0] == 0
            fn += (not flagged) and yw[0] == 1
            if flagged and len(stage2_calls) < 3:
                stage2_calls.append(explain_window([drain.template_text(b[0]) for b in buf]))
    # Summarise how many windows were flagged and how accurate the flags were.
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    out = {"messages": a.messages, "window": W, "threshold": a.threshold, "windows": n_win,
           "flagged": int(n_flag), "stage2_fraction": n_flag / max(1, n_win),
           "precision": prec, "recall": rec, "stage1_ms_per_window": 1000 * t_stage1 / max(1, n_win),
           "example_stage2_outputs": stage2_calls}
    print(json.dumps(out, indent=1, default=str))
    json.dump(out, open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                     "docs", "bgl_live_demo.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
