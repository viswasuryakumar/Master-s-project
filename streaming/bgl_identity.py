"""Check the node-identity shortcut with node IDs encoded as CATEGORIES (one-hot), not numbers.

  .venv/bin/python -m streaming.bgl_identity   -> docs/bgl_identity_results.json
Variants (chronological split, same windows/seeds as bgl_real):
  all_numeric_id : original identity features (modal node id as a number)    [from earlier run, recomputed]
  all_onehot_id  : modal node one-hot over the 50 most frequent TRAIN nodes (+other) + distinct-node count
  no_identity    : identity group removed
  onehot_only    : identity (one-hot) alone
  nodecount_only : only the number of distinct nodes in the window (no node names)
"""
import json
import os

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from streaming.bgl_real import (CACHE, TOPK, TRAIN_FRAC, featurize, scores, stack, windows_idx)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "bgl_identity_results.json")
WINDOWS, SEEDS, TOPN = [5, 20, 100], [42, 1, 2], 50
GROUPS = ["identity", "severity", "templates", "numeric"]


def onehot_identity(d, starts, W, top_nodes):
    idx = starts[:, None] + np.arange(W)[None, :]
    nd = d["node"][idx]
    modal = np.array([np.bincount(r).argmax() for r in nd])
    lut = np.full(int(d["node"].max()) + 1, TOPN, np.int32)
    lut[top_nodes] = np.arange(len(top_nodes))
    oh = np.zeros((len(starts), TOPN + 1), np.float32)
    oh[np.arange(len(starts)), lut[modal]] = 1.0
    nsorted = np.sort(nd, axis=1)
    ndist = 1 + (np.diff(nsorted, axis=1) != 0).sum(1)
    return oh, ndist.astype(np.float32)[:, None]


def main():
    d = dict(np.load(CACHE))
    N = len(d["tid"])
    split = int(N * TRAIN_FRAC)
    res = {}
    for seed in SEEDS:
        rng = np.random.RandomState(seed)
        counts = np.bincount(d["tid"][:split], minlength=int(d["tid"].max()) + 1)
        top = np.argsort(-counts)[:TOPK]
        top_nodes = np.argsort(-np.bincount(d["node"][:split]))[:TOPN]
        for W in WINDOWS:
            tr_s = windows_idx(0, split, W, 60000, rng)
            te_s = windows_idx(split, N, W, 40000, rng)
            Ftr, ytr, _ = featurize(d, tr_s, W, top)
            Fte, yte, _ = featurize(d, te_s, W, top)
            for F, s in ((Ftr, tr_s), (Fte, te_s)):
                oh, nc = onehot_identity(d, s, W, top_nodes)
                F["onehot"], F["nodecount"] = np.hstack([oh, nc]), nc
            cfgs = {
                "all_numeric_id": GROUPS,
                "all_onehot_id": ["onehot", "severity", "templates", "numeric"],
                "no_identity": ["severity", "templates", "numeric"],
                "onehot_only": ["onehot"],
                "nodecount_only": ["nodecount"],
            }
            r = {}
            for name, groups in cfgs.items():
                m = RandomForestClassifier(100, min_samples_leaf=3, n_jobs=-1, random_state=seed)
                m.fit(stack(Ftr, groups), ytr)
                r[name] = scores(yte, m.predict(stack(Fte, groups)))
            res.setdefault(str(W), {})[str(seed)] = r
            print(f"seed {seed} W={W}: " + "  ".join(f"{k}={v['f1']:.3f}" for k, v in r.items()), flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
    names = list(next(iter(next(iter(res.values())).values())))
    print("\nmean±std F1 over seeds")
    print("W | " + " | ".join(names))
    for W in res:
        print(W, "| " + " | ".join(
            "%.3f±%.3f" % (np.mean([res[W][s][n]["f1"] for s in res[W]]), np.std([res[W][s][n]["f1"] for s in res[W]]))
            for n in names))


if __name__ == "__main__":
    main()
