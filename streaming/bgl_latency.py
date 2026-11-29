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
    idx = np.flatnonzero(y)
    if len(idx) == 0:
        return []
    cuts = np.flatnonzero(np.diff(idx) > GAP)
    starts = np.r_[idx[0], idx[cuts + 1]]
    ends = np.r_[idx[cuts], idx[-1]]
    return list(zip(starts, ends))


def evaluate(flag, ends_arr, y_abs, eps, name):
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
        tr = windows_idx(0, split, W, 60000, rng)
        Ftr, ytr, ktr = featurize(d, tr, W, top)
        starts = np.arange(split, hi - W, STRIDE)
        Fte, yte, kte = featurize(d, starts, W, top)
        ends = starts + W - 1
        eps = episodes(d["y"][split:hi])
        eps = [(a + split, b + split) for a, b in eps]
        thr = max(range(1, 15), key=lambda t: (np.sum(((ktr >= t) == 1) & (ytr == 1)) * 2) /
                  (np.sum(ktr >= t) + np.sum(ytr == 1) + 1e-9))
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
