"""Live terminal demo: stream real BGL messages, raise alarms, name the suspect line.

  .venv/bin/python -m streaming.demo_live                  # ~1 minute, 400 windows
  .venv/bin/python -m streaming.demo_live --messages 20000 --delay 0.1

What you see:
  1. The detector is trained on the EARLY part of the log (messages 0-56%), and its alarm cutoff is tuned on the
     next slice (56-70%). The stream you watch comes from the LATER part (after 70%), which it has never seen.
  2. Messages are read one at a time. Every 20 messages form a window. The detector scores each window.
  3. When a window raises an alarm, the three most suspicious lines are shown. A line's suspicion is how often that
     kind of message was part of an alert in the training period (the 'retrieval prior').
  4. Because BGL marks alert lines, each alarm is checked against the answer key and shown with a tick or a cross.
Nothing here uses a GPU or an LLM.
"""
import argparse
import sys
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import precision_recall_curve

from streaming.bgl_real import CACHE, LOG, TOPK, TRAIN_FRAC, featurize, windows_idx
from streaming.drain import DrainLite

GROUPS = ["templates", "severity", "numeric"]
RED, GREEN, DIM, BOLD, END = "\033[91m", "\033[92m", "\033[2m", "\033[1m", "\033[0m"


def best_threshold(y, p):
    """Pick the alarm cutoff that gives the best F1.

    Args:
        y: true 0/1 labels of the validation windows.
        p: model scores (probabilities) for the same windows.

    Returns:
        The score value to use as the cutoff (raise an alarm when the score is at least this).
    """
    pr, rc, th = precision_recall_curve(y, p)
    f = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-9)
    return float(th[np.argmax(f)])


def stack(F):
    """Join the feature groups the detector uses (message types, severity, timing) into one matrix.

    Args:
        F: dict of feature matrices by group name.

    Returns:
        One matrix with the groups in the order of GROUPS.
    """
    return np.hstack([F[g] for g in GROUPS])


def main():
    """Run the live demo: stream real, unseen BGL messages and raise alarms with suspect lines.

    Steps:
        1. Train a gradient-boosting detector on windows from the early part of the log and tune
           its alarm cutoff on a later slice; build the per-message-type alert-rate table.
        2. Warm up the online message parser on the training period so message types get the
           same ids the model was trained with.
        3. Stream messages one at a time from the unseen period; every W messages form a window.
        4. Score each window. On an alarm, print the three most suspect lines (ranked by how
           often their message type was an alert in training) and check them against the
           answer key.
        5. Print a summary: windows, alarms, real versus false alarms, alert windows caught.

    Command-line options: --window, --messages, --delay and --from-start.
    """
    # Command-line options.
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=20)
    ap.add_argument("--messages", type=int, default=8000, help="how many messages to stream")
    ap.add_argument("--delay", type=float, default=0.05, help="seconds to pause per window (for a live feel)")
    ap.add_argument("--from-start", action="store_true", help="start at the beginning of the unseen period instead of just before the first alert")
    a = ap.parse_args()
    W = a.window

    # Load the parsed log and set the split points.
    d = dict(np.load(CACHE))
    N = len(d["tid"])
    split, cut = int(N * TRAIN_FRAC), int(N * TRAIN_FRAC * 0.8)
    V = len(d["templates"]) + 1
    d["ntpl"], d["nlev"] = V, len(d["levels"])
    rng = np.random.RandomState(0)

    # Step 1: train the detector and tune its alarm cutoff.
    print(f"{BOLD}Step 1/3  Training the detector on the early part of the log...{END}")
    top = np.argsort(-np.bincount(d["tid"][:cut], minlength=V))[:TOPK]
    Ff, yf, _ = featurize(d, windows_idx(0, cut, W, 40000, rng), W, top)
    Fv, yv, _ = featurize(d, windows_idx(cut, split, W, 30000, rng), W, top)
    model = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, random_state=0).fit(stack(Ff), yf)
    thr = best_threshold(yv, model.predict_proba(stack(Fv))[:, 1])
    cnt = np.bincount(d["tid"][:split], minlength=V).astype(float)
    alr = np.bincount(d["tid"][:split][d["y"][:split] == 1], minlength=V).astype(float)
    g = alr.sum() / cnt.sum()
    prior = (alr + 2 * g) / (cnt + 2)
    print(f"           trained on {len(yf):,} windows; alarm cutoff tuned on a later slice = {thr:.4f}")

    # Start just before the first alert (unless --from-start) so alarms appear quickly.
    first_alert = int(np.argmax(d["y"][split:] == 1)) + split
    start = split if a.from_start else max(split, first_alert - 300)
    print(f"{BOLD}Step 2/3  Warming up the online message parser on the training period...{END}")
    # Step 2: the online parser reads the training period first so message types get the same ids.
    drain, nodes = DrainLite(), {}
    levels = {n: i for i, n in enumerate(d["levels"])}
    buf = []
    stats = dict(windows=0, alarms=0, true_alarms=0, alert_windows=0, caught=0, msgs=0)
    print(f"{BOLD}Step 3/3  Streaming {a.messages:,} unseen messages ({W} per window). Alarm = detector score >= {thr:.4f}{END}\n")
    kept = 0
    t_start = time.time()
    # Step 3: stream messages one at a time; every W messages form a window.
    with open(LOG, encoding="latin-1") as f:
        for line in f:
            p = line.split(None, 9)
            if len(p) < 10:
                continue
            i, kept = kept, kept + 1
            text = p[9].strip()
            cid = drain.add(text)
            node = nodes.setdefault(p[3], len(nodes))
            if i < start:
                continue
            if i - start >= a.messages:
                break
            ts = int(p[1]) + int(p[4][-6:]) / 1e6
            buf.append((cid, levels.get(p[8], 0), node, ts, 0 if p[0] == "-" else 1, text))
            stats["msgs"] += 1
            if len(buf) < W:
                continue
            w = {k: np.array([b[j] for b in buf]) for k, j in (("tid", 0), ("lvl", 1), ("node", 2), ("ts", 3), ("y", 4))}
            w.update(kw=d["kw"], ntpl=V, nlev=d["nlev"])
            # Turn the window into a feature row and score it.
            Fw, yw, _ = featurize(w, np.array([0]), W, top)
            prob = float(model.predict_proba(stack(Fw))[0, 1])
            truth = bool(yw[0])
            stats["windows"] += 1
            stats["alert_windows"] += truth
            label = f"window {stats['windows']:4d}  score {prob:.3f}"
            # Alarm: show whether it is a real alert and the three most suspect message types.
            if prob >= thr:
                stats["alarms"] += 1
                stats["true_alarms"] += truth
                stats["caught"] += truth
                verdict = f"{GREEN}real alert in this window{END}" if truth else f"{RED}false alarm{END}"
                print(f"{BOLD}{RED}ALARM{END} {label}  -> {verdict}")
                order = np.argsort(-(prior[w['tid']] + 1e-6 * np.random.rand(W)))
                sus, seen = [], set()
                for s_ in order:                       # show three DIFFERENT message types
                    if w['tid'][s_] not in seen:
                        seen.add(w['tid'][s_]); sus.append(s_)
                    if len(sus) == 3:
                        break
                for r, s in enumerate(sus, 1):
                    mark = f"{GREEN}labelled alert{END}" if w["y"][s] else f"{DIM}not labelled{END}"
                    print(f"      suspect {r}: line {s + 1:2d}  (past alert rate of this message type {prior[w['tid'][s]]:.0%}, {mark})")
                    print(f"                {DIM}{buf[s][5][:110]}{END}")
            else:
                miss = f"  {RED}(missed a real alert){END}" if truth else ""
                print(f"{DIM}ok    {label}{END}{miss}")
            buf = []
            time.sleep(a.delay)
    # Summary of the run.
    s = stats
    print(f"\n{BOLD}Summary{END}: {s['msgs']:,} messages, {s['windows']} windows in {time.time() - t_start:.0f}s")
    print(f"  windows containing a real alert: {s['alert_windows']}; alarms raised: {s['alarms']} "
          f"(real: {s['true_alarms']}, false: {s['alarms'] - s['true_alarms']})")
    if s["alert_windows"]:
        print(f"  caught {s['caught']} of {s['alert_windows']} real-alert windows ({s['caught'] / s['alert_windows']:.0%}); "
              f"alarm precision {s['true_alarms'] / max(1, s['alarms']):.0%}")


if __name__ == "__main__":
    sys.exit(main())
