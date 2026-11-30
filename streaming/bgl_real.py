"""Real BGL (Loghub) experiment: keyword rule vs streaming feature sets, ablations, split check.

Usage (repo root):
  .venv/bin/python -m streaming.bgl_real parse        # one-off: parse 4.7M lines -> cache npz
  .venv/bin/python -m streaming.bgl_real run          # experiment -> docs/bgl_real_results.json
CPU only. Data: data/BGL_full/BGL.log (Loghub; Oliner & Stearley 2007).
"""
import json
import os
import sys
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score

from streaming.drain import DrainLite

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "data", "BGL_full", "BGL.log")
CACHE = os.path.join(ROOT, "data", "BGL_full", "parsed.npz")
OUT = os.path.join(ROOT, "docs", "bgl_real_results.json")
KEYWORDS = {"error": 2, "fail": 2, "fatal": 3, "critical": 3, "exception": 2, "corrupt": 2,
            "fault": 2, "unable": 1, "panic": 3, "timeout": 1, "denied": 1}   # same as bgl_demo.py
WINDOWS = [5, 10, 20, 50, 100]
SEEDS = [42, 1, 2]
TRAIN_FRAC = 0.7
N_TRAIN, N_TEST, TOPK = 60000, 40000, 150


def kw_score(text):
    """Score a text by the error words it contains (the keyword baseline).

    Every word in KEYWORDS (for example 'error', 'fatal', 'panic') found in the lower-cased text
    adds its weight to the score.

    Args:
        text: message text.

    Returns:
        Total weight of the matched words (0 if none match).
    """
    low = text.lower()
    return sum(w for k, w in KEYWORDS.items() if k in low)


def parse():
    """Parse the whole BGL log once and cache it as arrays.

    Reads data/BGL_full/BGL.log line by line, splits each line into fields, turns the message text
    into a message type with the online template miner, and records for every message: message type
    id, severity id, node id, time in seconds and alert label (0 normal, 1 alert). Also stores the
    text of every message type and its keyword score. Everything is saved to parsed.npz so the
    experiments start in seconds. Prints progress every million lines and totals at the end.
    """
    # Online template miner, plus lookup tables that give each distinct severity and node a small integer id.
    drain = DrainLite()
    nodes, levels = {}, {}
    tid, lvl, node, ts, y = [], [], [], [], []
    t0 = time.time()
    # Read the log line by line (the file is about 740 MB, so it is never loaded whole).
    with open(LOG, encoding="latin-1") as f:
        for i, line in enumerate(f):
            # Split into at most 10 fields: label, epoch, date, node, timestamp, node, source, component, severity, message.
            p = line.split(None, 9)
            if len(p) < 10:
                continue
            # Store one number per message for each column needed later.
            tid.append(drain.add(p[9].strip()))
            lvl.append(levels.setdefault(p[8], len(levels)))
            node.append(nodes.setdefault(p[3], len(nodes)))
            ts.append(int(p[1]) + int(p[4][-6:]) / 1e6)
            y.append(0 if p[0] == "-" else 1)
            if i % 1000000 == 0:
                print(f"{i} lines, {len(drain.templates)} templates, {time.time()-t0:.0f}s", flush=True)
    # Pre-compute the keyword score of every message type once.
    kw = np.array([kw_score(drain.template_text(c)) for c in range(len(drain.templates))], np.int16)
    # Cache everything to disk so later scripts start in seconds.
    np.savez_compressed(CACHE, tid=np.array(tid, np.int32), lvl=np.array(lvl, np.int8),
                        node=np.array(node, np.int32), ts=np.array(ts), y=np.array(y, np.int8), kw=kw,
                        templates=np.array([drain.template_text(c) for c in range(len(drain.templates))]),
                        levels=np.array(list(levels)))
    print("messages", len(tid), "templates", len(drain.templates), "alerts", int(np.sum(y)), "levels", list(levels))


def windows_idx(lo, hi, W, n, rng):
    """Choose non-overlapping window start positions inside a period of the log.

    Windows tile [lo, hi) from a random starting offset (so different seeds cut the log at different
    places); if more than n windows fit, n of them are picked at random.

    Args:
        lo, hi: start (inclusive) and end (exclusive) message positions of the period.
        W: window size in messages.
        n: maximum number of windows to return.
        rng: numpy RandomState used for the offset and the sampling.

    Returns:
        Array of window start positions.
    """
    start = lo + rng.randint(W)
    starts = np.arange(start, hi - W, W)
    if len(starts) > n:
        starts = rng.choice(starts, n, replace=False)
    return starts


def featurize(d, starts, W, top):
    """Turn windows of messages into one row of numbers per window.

    For each window of W consecutive messages, build four feature groups:
        identity   most common node and number of distinct nodes
        severity   share of the window at each severity level
        templates  share of the window taken by each of the `top` most common message types, one
                   shared 'other' share for rarer types, plus the entropy and the number of
                   distinct types
        numeric    log-scaled duration, mean gap, max gap and message rate
    It also computes each window's label and its keyword-rule score.

    Args:
        d: dict of cached arrays (tid, lvl, node, ts, y, kw; optional ntpl and nlev).
        starts: window start positions.
        W: window size in messages.
        top: ids of the most common message types that get their own column.

    Returns:
        (feats, labels, keyword_scores): dict of feature matrices by group; a 0/1 label per window
        (1 if any alert line is inside); and the keyword score summed over each window.
    """
    # Row i of idx lists the W message positions of window i.
    idx = starts[:, None] + np.arange(W)[None, :]
    n = len(starts)
    t, l, nd, ts, y = d["tid"][idx], d["lvl"][idx], d["node"][idx], d["ts"][idx], d["y"][idx]
    # templates: top-K bag + other share + entropy + distinct count
    tmap = np.full(int(d.get("ntpl", d["tid"].max() + 2)), TOPK, np.int32)
    tmap[top] = np.arange(len(top))
    tm = tmap[t]
    # Message-type features: share of the window taken by each of the top-K types (all rarer types share one bucket).
    bag = np.zeros((n, TOPK + 1), np.float32)
    np.add.at(bag, (np.repeat(np.arange(n), W), tm.ravel()), 1.0)
    bag /= W
    # Variety of types: number of distinct types and the entropy of the type mix.
    srt = np.sort(t, axis=1)
    distinct = 1 + (np.diff(srt, axis=1) != 0).sum(1)
    ent = np.zeros(n)
    for i in range(n):
        _, c = np.unique(srt[i], return_counts=True)
        q = c / W
        ent[i] = -(q * np.log(q)).sum()
    # Identity features: the most common node and the number of distinct nodes.
    nsorted = np.sort(nd, axis=1)
    ndist = 1 + (np.diff(nsorted, axis=1) != 0).sum(1)
    top_node = np.array([np.bincount(r).argmax() for r in nd])
    # Severity features: share of the window at each severity level.
    nlev = int(d.get("nlev", d["lvl"].max() + 1))
    sev = np.zeros((n, nlev), np.float32)
    np.add.at(sev, (np.repeat(np.arange(n), W), l.ravel()), 1.0)
    sev /= W
    # Timing features: duration, mean and max gap, and message rate (log-scaled).
    gaps = np.diff(ts, axis=1)
    dur = ts[:, -1] - ts[:, 0]
    num = np.stack([np.log1p(dur), np.log1p(gaps.mean(1)), np.log1p(gaps.max(1)), np.log1p(W / (dur + 1e-3))], 1)
    # Keyword baseline score for each window.
    kws = d["kw"][t].sum(1)
    # Package the four groups; a window's label is 1 if any line in it is an alert.
    feats = {"identity": np.stack([top_node, ndist], 1).astype(np.float32), "severity": sev,
             "templates": np.hstack([bag, ent[:, None], distinct[:, None]]).astype(np.float32),
             "numeric": num.astype(np.float32)}
    return feats, (y.max(1)).astype(int), kws


def scores(y, p):
    """Compute F1, precision and recall for 0/1 predictions.

    Args:
        y: true 0/1 labels.
        p: predicted 0/1 labels.

    Returns:
        Dict with keys f1, precision and recall (a metric is 0 when it is undefined).
    """
    return {"f1": f1_score(y, p, zero_division=0), "precision": precision_score(y, p, zero_division=0),
            "recall": recall_score(y, p, zero_division=0)}


def stack(f, groups):
    """Join the chosen feature groups side by side into one matrix.

    Args:
        f: dict of feature matrices by group name.
        groups: names of the groups to use, in order.

    Returns:
        One matrix with the groups concatenated column-wise.
    """
    return np.hstack([f[g] for g in groups])


def run():
    """Main BGL experiment: keyword rule against the model, feature-group ablations, and a leakage check.

    Steps:
        1. Load the cached arrays and fix the chronological split (first 70% train, rest test).
        2. For each seed and window size, pick training and test windows at random and build feature rows.
        3. Keyword baseline: choose the best cutoff on training windows, apply it to test windows.
        4. Train a random forest for every feature-group combination (all groups, each group
           removed, each group alone) and score it on the test windows.
        5. Leakage check: train and test on a random split of windows from the whole log.
        6. Write docs/bgl_real_results.json.
    """
    # Load the cached arrays and fix the chronological split point.
    d = dict(np.load(CACHE))
    N = len(d["tid"])
    split = int(N * TRAIN_FRAC)
    GROUPS = ["identity", "severity", "templates", "numeric"]
    res = {}
    for seed in SEEDS:
        rng = np.random.RandomState(seed)
        # The 150 most common message types are chosen from the training period only.
        counts = np.bincount(d["tid"][:split], minlength=int(d["tid"].max()) + 1)
        top = np.argsort(-counts)[:TOPK]
        for W in WINDOWS:
            # Pick non-overlapping windows at random from the training and test periods.
            tr_s = windows_idx(0, split, W, N_TRAIN, rng)
            te_s = windows_idx(split, N, W, N_TEST, rng)
            # Turn windows into feature rows.
            Ftr, ytr, ktr = featurize(d, tr_s, W, top)
            Fte, yte, kte = featurize(d, te_s, W, top)
            r = {"test_alert_rate": float(yte.mean()), "train_alert_rate": float(ytr.mean())}
            # Keyword baseline: best threshold on training windows, then applied to the test windows.
            thr = max(range(1, 15), key=lambda t: f1_score(ytr, (ktr >= t).astype(int), zero_division=0))
            r["keyword"] = {**scores(yte, (kte >= thr).astype(int)), "threshold": thr}
            # Feature-group ablation: retrain with groups removed or used alone.
            cfgs = {"all": GROUPS, "-identity": [g for g in GROUPS if g != "identity"],
                    "-severity": [g for g in GROUPS if g != "severity"],
                    "-templates": [g for g in GROUPS if g != "templates"],
                    "-numeric": [g for g in GROUPS if g != "numeric"],
                    "identity_only": ["identity"], "severity_only": ["severity"],
                    "templates_only": ["templates"], "numeric_only": ["numeric"]}
            for name, groups in cfgs.items():
                m = RandomForestClassifier(100, min_samples_leaf=3, n_jobs=-1, random_state=seed)
                m.fit(stack(Ftr, groups), ytr)
                r[name] = scores(yte, m.predict(stack(Fte, groups)))
            # leakage check: random split over ALL windows (adjacent windows in both sets)
            all_s = windows_idx(0, N, W, N_TRAIN + N_TEST, rng)
            Fa, ya, _ = featurize(d, all_s, W, top)
            msk = rng.rand(len(ya)) < 0.6
            m = RandomForestClassifier(100, min_samples_leaf=3, n_jobs=-1, random_state=seed)
            m.fit(stack(Fa, GROUPS)[msk], ya[msk])
            r["all_random_split"] = scores(ya[~msk], m.predict(stack(Fa, GROUPS)[~msk]))
            res.setdefault(str(W), {})[str(seed)] = r
            print(f"seed {seed} W={W}: kw f1={r['keyword']['f1']:.3f} all f1={r['all']['f1']:.3f} "
                  f"random-split f1={r['all_random_split']['f1']:.3f} test alert rate={r['test_alert_rate']:.3f}", flush=True)
    json.dump({"seeds": SEEDS, "windows": WINDOWS, "n_messages": N, "split_index": split, "runs": res},
              open(OUT, "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    {"parse": parse, "run": run}[sys.argv[1]]()
