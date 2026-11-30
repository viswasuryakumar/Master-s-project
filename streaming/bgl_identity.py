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
    """Describe the machines seen in each window as a one-hot category.

    For every window of W messages, find the node that sent the most messages (the modal node)
    and encode it as a one-hot vector over `top_nodes` (the most frequent nodes in the training
    period) plus one 'other' slot. Also count how many different nodes appear in the window.

    Args:
        d: dict of cached log arrays; uses d["node"], the node id of every message.
        starts: array of window start positions into those arrays.
        W: number of messages per window.
        top_nodes: ids of the most frequent training nodes that get their own category.

    Returns:
        (one_hot, distinct_nodes): a (windows x (len(top_nodes)+1)) float matrix and a
        (windows x 1) column holding the number of distinct nodes in each window.
    """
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
    """Test whether node identity is a shortcut, encoding it as a category instead of a number.

    Steps:
        1. Load the parsed BGL arrays and fix the chronological split (first 70% train, rest test).
        2. For each seed and window size, pick training windows and later-period test windows at random.
        3. Build the usual feature groups plus a one-hot identity group and a node-count group.
        4. Retrain a random forest for each variant: numeric node id, one-hot node id,
           no identity, one-hot alone, node count alone.
        5. Score F1, precision and recall on the test windows, write docs/bgl_identity_results.json
           and print the mean and standard deviation of F1 over seeds.
    """
    # Load data and fix the chronological split.
    d = dict(np.load(CACHE))
    N = len(d["tid"])
    split = int(N * TRAIN_FRAC)
    res = {}
    for seed in SEEDS:
        rng = np.random.RandomState(seed)
        counts = np.bincount(d["tid"][:split], minlength=int(d["tid"].max()) + 1)
        top = np.argsort(-counts)[:TOPK]
        # The 50 most frequent nodes in training are the categories for the one-hot identity feature.
        top_nodes = np.argsort(-np.bincount(d["node"][:split]))[:TOPN]
        for W in WINDOWS:
            # Pick training and test windows at random.
            tr_s = windows_idx(0, split, W, 60000, rng)
            te_s = windows_idx(split, N, W, 40000, rng)
            Ftr, ytr, _ = featurize(d, tr_s, W, top)
            Fte, yte, _ = featurize(d, te_s, W, top)
            # Add the categorical identity features to both feature sets.
            for F, s in ((Ftr, tr_s), (Fte, te_s)):
                oh, nc = onehot_identity(d, s, W, top_nodes)
                F["onehot"], F["nodecount"] = np.hstack([oh, nc]), nc
            # Variants: numeric ID, one-hot ID, no identity, and identity alone.
            cfgs = {
                "all_numeric_id": GROUPS,
                "all_onehot_id": ["onehot", "severity", "templates", "numeric"],
                "no_identity": ["severity", "templates", "numeric"],
                "onehot_only": ["onehot"],
                "nodecount_only": ["nodecount"],
            }
            r = {}
            # Fit each variant and score it on the later period.
            for name, groups in cfgs.items():
                m = RandomForestClassifier(100, min_samples_leaf=3, n_jobs=-1, random_state=seed)
                m.fit(stack(Ftr, groups), ytr)
                r[name] = scores(yte, m.predict(stack(Fte, groups)))
            res.setdefault(str(W), {})[str(seed)] = r
            print(f"seed {seed} W={W}: " + "  ".join(f"{k}={v['f1']:.3f}" for k, v in r.items()), flush=True)
    # Save the results and print the mean over seeds.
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
