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
    low = text.lower()
    return sum(w for k, w in KEYWORDS.items() if k in low)


def parse():
    drain = DrainLite()
    nodes, levels = {}, {}
    tid, lvl, node, ts, y = [], [], [], [], []
    t0 = time.time()
    with open(LOG, encoding="latin-1") as f:
        for i, line in enumerate(f):
            p = line.split(None, 9)
            if len(p) < 10:
                continue
            tid.append(drain.add(p[9].strip()))
            lvl.append(levels.setdefault(p[8], len(levels)))
            node.append(nodes.setdefault(p[3], len(nodes)))
            ts.append(int(p[1]) + int(p[4][-6:]) / 1e6)
            y.append(0 if p[0] == "-" else 1)
            if i % 1000000 == 0:
                print(f"{i} lines, {len(drain.templates)} templates, {time.time()-t0:.0f}s", flush=True)
    kw = np.array([kw_score(drain.template_text(c)) for c in range(len(drain.templates))], np.int16)
    np.savez_compressed(CACHE, tid=np.array(tid, np.int32), lvl=np.array(lvl, np.int8),
                        node=np.array(node, np.int32), ts=np.array(ts), y=np.array(y, np.int8), kw=kw,
                        templates=np.array([drain.template_text(c) for c in range(len(drain.templates))]),
                        levels=np.array(list(levels)))
    print("messages", len(tid), "templates", len(drain.templates), "alerts", int(np.sum(y)), "levels", list(levels))


def windows_idx(lo, hi, W, n, rng):
    """Non-overlapping windows within [lo, hi) at a random offset; sample n of them."""
    start = lo + rng.randint(W)
    starts = np.arange(start, hi - W, W)
    if len(starts) > n:
        starts = rng.choice(starts, n, replace=False)
    return starts


def featurize(d, starts, W, top):
    idx = starts[:, None] + np.arange(W)[None, :]
    n = len(starts)
    t, l, nd, ts, y = d["tid"][idx], d["lvl"][idx], d["node"][idx], d["ts"][idx], d["y"][idx]
    # templates: top-K bag + other share + entropy + distinct count
    tmap = np.full(int(d.get("ntpl", d["tid"].max() + 2)), TOPK, np.int32)
    tmap[top] = np.arange(len(top))
    tm = tmap[t]
    bag = np.zeros((n, TOPK + 1), np.float32)
    np.add.at(bag, (np.repeat(np.arange(n), W), tm.ravel()), 1.0)
    bag /= W
    srt = np.sort(t, axis=1)
    distinct = 1 + (np.diff(srt, axis=1) != 0).sum(1)
    ent = np.zeros(n)
    for i in range(n):
        _, c = np.unique(srt[i], return_counts=True)
        q = c / W
        ent[i] = -(q * np.log(q)).sum()
    nsorted = np.sort(nd, axis=1)
    ndist = 1 + (np.diff(nsorted, axis=1) != 0).sum(1)
    top_node = np.array([np.bincount(r).argmax() for r in nd])
    nlev = int(d.get("nlev", d["lvl"].max() + 1))
    sev = np.zeros((n, nlev), np.float32)
    np.add.at(sev, (np.repeat(np.arange(n), W), l.ravel()), 1.0)
    sev /= W
    gaps = np.diff(ts, axis=1)
    dur = ts[:, -1] - ts[:, 0]
    num = np.stack([np.log1p(dur), np.log1p(gaps.mean(1)), np.log1p(gaps.max(1)), np.log1p(W / (dur + 1e-3))], 1)
    kws = d["kw"][t].sum(1)
    feats = {"identity": np.stack([top_node, ndist], 1).astype(np.float32), "severity": sev,
             "templates": np.hstack([bag, ent[:, None], distinct[:, None]]).astype(np.float32),
             "numeric": num.astype(np.float32)}
    return feats, (y.max(1)).astype(int), kws


def scores(y, p):
    return {"f1": f1_score(y, p, zero_division=0), "precision": precision_score(y, p, zero_division=0),
            "recall": recall_score(y, p, zero_division=0)}


def stack(f, groups):
    return np.hstack([f[g] for g in groups])


def run():
    d = dict(np.load(CACHE))
    N = len(d["tid"])
    split = int(N * TRAIN_FRAC)
    GROUPS = ["identity", "severity", "templates", "numeric"]
    res = {}
    for seed in SEEDS:
        rng = np.random.RandomState(seed)
        counts = np.bincount(d["tid"][:split], minlength=int(d["tid"].max()) + 1)
        top = np.argsort(-counts)[:TOPK]
        for W in WINDOWS:
            tr_s = windows_idx(0, split, W, N_TRAIN, rng)
            te_s = windows_idx(split, N, W, N_TEST, rng)
            Ftr, ytr, ktr = featurize(d, tr_s, W, top)
            Fte, yte, kte = featurize(d, te_s, W, top)
            r = {"test_alert_rate": float(yte.mean()), "train_alert_rate": float(ytr.mean())}
            thr = max(range(1, 15), key=lambda t: f1_score(ytr, (ktr >= t).astype(int), zero_division=0))
            r["keyword"] = {**scores(yte, (kte >= thr).astype(int)), "threshold": thr}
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
