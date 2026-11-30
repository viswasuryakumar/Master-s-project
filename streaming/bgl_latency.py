"""Time-to-detect on real BGL: how many messages after an alert burst starts does each detector fire?

  .venv/bin/python -m streaming.bgl_latency  -> docs/bgl_latency_results.json

Windows end every STRIDE messages over the first TEST_MSGS messages of the test period. An
'episode' is a run of alert messages with gaps <= GAP messages. Latency = (end of first flagged
window ending inside the episode) - (episode onset). False alarms are flagged windows that
contain no alert message and end >GAP messages from any episode.
"""
import json
import os

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from streaming.bgl_real import CACHE, TOPK, TRAIN_FRAC, featurize, stack, windows_idx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "bgl_latency_results.json")
W, STRIDE, TEST_MSGS, GAP, SEEDS = 20, 5, 600000, 100, [42, 1, 2]
GROUPS = ["identity", "severity", "templates", "numeric"]


def episodes(y):
    """Group alert messages into alert episodes.

    Consecutive alert messages belong to the same episode while the gap between them is at most
    GAP messages.

    Args:
        y: 0/1 array, 1 where a message is an alert line.

    Returns:
        List of (first_alert_index, last_alert_index) pairs, one per episode (empty if no alerts).
    """
    idx = np.flatnonzero(y)
    if len(idx) == 0:
        return []
    cuts = np.flatnonzero(np.diff(idx) > GAP)
    starts = np.r_[idx[0], idx[cuts + 1]]
    ends = np.r_[idx[cuts], idx[-1]]
    return list(zip(starts, ends))


def evaluate(flag, ends_arr, y_abs, eps, name):
    """Measure how well a detector's alarms cover alert episodes.

    For every episode, look at the windows that end inside it. The episode counts as detected if
    any of those windows is flagged, and its latency is the number of messages between the start
    of the episode and the end of the first flagged window. Windows further than GAP messages from
    every episode are 'quiet'; the flagged share of those is the false-alarm rate.

    Args:
        flag: boolean array, True where the detector raised an alarm for a window.
        ends_arr: absolute message position at which each window ends.
        y_abs: alert label of every message (kept for reference, not used in the computation).
        eps: list of (start, end) episodes in absolute message positions.
        name: label of the detector (not used in the computation).

    Returns:
        Dict with the number of episodes, the share detected, median and 90th-percentile latency
        in messages, and false alarms per 1,000 quiet windows.
    """
    lat, detected = [], 0
    near = np.zeros(len(flag), bool)
    for (a, b) in eps:
        sel = np.flatnonzero((ends_arr >= a) & (ends_arr <= b))
        near |= (ends_arr >= a - GAP) & (ends_arr <= b + GAP)
        hit = sel[flag[sel]]
        if len(hit):
            detected += 1
            lat.append(int(ends_arr[hit[0]] - a))
    quiet = ~near
    return {"episodes": len(eps), "detected": detected / max(1, len(eps)),
            "median_latency_msgs": float(np.median(lat)) if lat else None,
            "p90_latency_msgs": float(np.percentile(lat, 90)) if lat else None,
            "false_alarms_per_1k_quiet_windows": 1000 * float(flag[quiet].mean())}


def main():
    """Compare alarm speed and false alarms of the keyword rule and the model on real alert episodes.

    Steps:
        1. Load the parsed BGL arrays; the test stream is the first TEST_MSGS messages after the 70% split.
        2. For each seed, train a random forest on randomly chosen training windows and pick the keyword
           rule's cutoff on the same training windows.
        3. Score test windows that end every STRIDE messages, as a live stream would.
        4. Find the alert episodes in the test stream and evaluate the keyword rule, the model, and
           the model without node identity (all episodes, then only long episodes).
        5. Write docs/bgl_latency_results.json and print the mean over seeds.
    """
    # Load data. The test stream is the first TEST_MSGS messages after the 70% split.
    d = dict(np.load(CACHE))
    N = len(d["tid"])
    split = int(N * TRAIN_FRAC)
    d["ntpl"], d["nlev"] = len(d["templates"]) + 1, len(d["levels"])
    hi = min(N, split + TEST_MSGS)
    res = {}
    for seed in SEEDS:
        rng = np.random.RandomState(seed)
        counts = np.bincount(d["tid"][:split], minlength=d["ntpl"])
        top = np.argsort(-counts)[:TOPK]
        # Train on randomly chosen windows, then score test windows every STRIDE messages like a live stream.
        tr = windows_idx(0, split, W, 60000, rng)
        Ftr, ytr, ktr = featurize(d, tr, W, top)
        starts = np.arange(split, hi - W, STRIDE)
        Fte, yte, kte = featurize(d, starts, W, top)
        ends = starts + W - 1
        # Alert episodes in the test period, converted to absolute positions.
        eps = episodes(d["y"][split:hi])
        eps = [(a + split, b + split) for a, b in eps]
        # Keyword baseline: cutoff chosen on training windows.
        thr = max(range(1, 15), key=lambda t: (np.sum(((ktr >= t) == 1) & (ytr == 1)) * 2) /
                  (np.sum(ktr >= t) + np.sum(ytr == 1) + 1e-9))
        # Evaluate the keyword rule, then the model with and without node identity.
        out = {"keyword": evaluate(kte >= thr, ends, d["y"], eps, "keyword")}
        for name, groups in (("streaming_all", GROUPS), ("streaming_no_identity", GROUPS[1:])):
            m = RandomForestClassifier(100, min_samples_leaf=3, n_jobs=-1, random_state=seed)
            m.fit(stack(Ftr, groups), ytr)
            out[name] = evaluate(m.predict(stack(Fte, groups)) == 1, ends, d["y"], eps, name)
        # long episodes only (>= W alert messages): early detection is meaningful there
        long_eps = [(a, b) for a, b in eps if b - a + 1 >= W]
        out["_n_long_episodes"] = len(long_eps)
        out["long_keyword"] = evaluate(kte >= thr, ends, d["y"], long_eps, "keyword")
        for name, groups in (("streaming_all", GROUPS), ("streaming_no_identity", GROUPS[1:])):
            m = RandomForestClassifier(100, min_samples_leaf=3, n_jobs=-1, random_state=seed)
            m.fit(stack(Ftr, groups), ytr)
            out["long_" + name] = evaluate(m.predict(stack(Fte, groups)) == 1, ends, d["y"], long_eps, name)
        res[str(seed)] = out
        print(seed, json.dumps({k: (v if not isinstance(v, dict) else {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()}) for k, v in out.items()}), flush=True)
    # Save the results and print the mean over seeds.
    json.dump(res, open(OUT, "w"), indent=1)
    print("\nmean over seeds")
    for k in res["42"]:
        if k.startswith("_"):
            print(k, res["42"][k]); continue
        row = {}
        for f in res["42"][k]:
            vals = [res[s][k][f] for s in res if res[s][k][f] is not None]
            row[f] = round(float(np.mean(vals)), 3) if vals else None
        print(k, row)


if __name__ == "__main__":
    main()
