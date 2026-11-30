"""Retrieve similar past windows to localise the responsible line (real BGL, CPU only).

  .venv/bin/python -m streaming.retrieve_windows -> docs/bgl_retrieval_results.json

Global prior (earlier): score a line by how often its message TYPE was an alert anywhere in the training period.
Window retrieval (this file): find the k most similar TRAINING windows (cosine similarity of tf-idf weighted
message-type counts) and score a line by how often its type was an alert inside those neighbours only:
    score(type) = (alerts_in_neighbours + m * global_prior) / (lines_in_neighbours + m),  m = 2
so context decides: the same message type can be a likely culprit in one situation and harmless in another.
The retrieval index uses ONLY the training period (first 70%); test windows come from the last 30%.
Evaluated on the same kind of hard windows as before (alert lines <=25% of a 20-message window).
k = 5, 20, 50 are all reported; none is tuned on test.
"""
import json
import os
import sys

import numpy as np

from streaming.bgl_real import CACHE, TRAIN_FRAC

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "bgl_retrieval_results.json")
W, SEEDS, N_INDEX, N_TEST, KS, M = 20, [42, 1, 2], 60000, 3000, [5, 20, 50], 2.0


def count_matrix(t, V):
    """Count how many times each message type occurs in each window.

    Args:
        t: (windows x W) message-type ids.
        V: number of message types (including the pad slot).

    Returns:
        (windows x V) float matrix of counts.
    """
    n = len(t)
    c = np.zeros((n, V), np.float32)
    np.add.at(c, (np.repeat(np.arange(n), W), t.ravel()), 1.0)
    return c


def loc_metrics(S, yl):
    """Score line rankings against the labelled alert lines.

    Args:
        S: (windows x W) line scores.
        yl: (windows x W) 0/1 matrix, 1 where a line is a labelled alert line.

    Returns:
        Dict with top1 (best-ranked line is an alert), top3 (an alert is among the three best) and
        mrr (mean reciprocal rank of the first alert).
    """
    order = np.argsort(-S, axis=1)
    ranked = np.take_along_axis(yl, order, axis=1)
    first = ranked.argmax(1)
    return {"top1": float(ranked[:, 0].mean()), "top3": float(ranked[:, :3].max(1).mean()),
            "mrr": float((1.0 / (first + 1)).mean())}


def main():
    """Score lines using similar past windows and write docs/bgl_retrieval_results.json.

    Steps:
        1. Load the parsed BGL arrays; the retrieval index uses only the training period (first 70%).
        2. Build the global prior: how often each message type was an alert in training.
        3. Describe every indexed training window and every hard test window by tf-idf weighted
           message-type counts, and compute cosine similarity between them.
        4. For each test window take the k most similar training windows (k = 5, 20, 50) and score a
           line by how often its type was an alert inside those neighbours (blended with the global prior).
        5. Compare with random, keyword and global-prior scorers on top-1, top-3 and MRR.
    """
    # Load data. The retrieval index uses only the training period.
    d = dict(np.load(CACHE))
    N = len(d["tid"])
    split = int(N * TRAIN_FRAC)
    V = len(d["templates"]) + 1
    # Global prior: how often each message type was an alert in training (smoothed).
    cnt = np.bincount(d["tid"][:split], minlength=V).astype(float)
    alr = np.bincount(d["tid"][:split][d["y"][:split] == 1], minlength=V).astype(float)
    g = alr.sum() / cnt.sum()
    prior = ((alr + 2 * g) / (cnt + 2)).astype(np.float32)
    res = {}
    for seed in SEEDS:
        rng = np.random.RandomState(seed)
        # retrieval index: contiguous training windows
        st = np.arange(rng.randint(W), split - W, W)
        st = rng.choice(st, min(N_INDEX, len(st)), replace=False)
        idx_tr = st[:, None] + np.arange(W)[None, :]
        t_tr, y_tr = d["tid"][idx_tr], d["y"][idx_tr]
        C = count_matrix(t_tr, V)
        A = count_matrix(np.where(y_tr == 1, t_tr, V - 1), V)       # alert lines per type; non-alert lines dumped on pad column
        A[:, V - 1] = 0
        # tf-idf weighting so very common message types matter less in the similarity.
        df = (C > 0).sum(0)
        idf = (np.log((len(C) + 1) / (df + 1)) + 1).astype(np.float32)
        Xn = C * idf
        Xn /= np.maximum(np.linalg.norm(Xn, axis=1, keepdims=True), 1e-9)
        # hard test windows
        st = np.arange(split + rng.randint(W), N - W, W)
        st = rng.choice(st, min(20 * N_TEST, len(st)), replace=False)
        idx = st[:, None] + np.arange(W)[None, :]
        yl = d["y"][idx]
        hard = (yl.sum(1) >= 1) & (yl.mean(1) <= 0.25)
        idx, yl = idx[hard][:N_TEST], yl[hard][:N_TEST]
        t = d["tid"][idx]
        n = len(yl)
        Q = count_matrix(t, V) * idf
        Q /= np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-9)
        # Cosine similarity of every test window to every indexed training window.
        sim = Q @ Xn.T
        # Tiny random noise breaks ties, so no scorer benefits from line position.
        noise = rng.rand(n, W) * 1e-6
        out = {"hard_windows": int(n)}
        out["random"] = loc_metrics(rng.rand(n, W), yl)
        out["keyword"] = loc_metrics(d["kw"][t].astype(float) + noise, yl)
        out["global_prior"] = loc_metrics(prior[t] + noise, yl)
        # Window retrieval: score a line by alert rates among the k most similar training windows.
        for k in KS:
            nb = np.argpartition(-sim, k, axis=1)[:, :k]
            cl, al = C[nb].sum(1), A[nb].sum(1)                    # n x V neighbour counts
            rows = np.arange(n)[:, None]
            local = (al[rows, t] + M * prior[t]) / (cl[rows, t] + M)
            out[f"window_retrieval_k{k}"] = loc_metrics(local + noise, yl)
            out[f"window_retrieval_k{k}"]["mean_neighbour_similarity"] = float(np.take_along_axis(sim, nb, axis=1).mean())
        res[str(seed)] = out
        print(seed, {k: round(v["top1"], 3) for k, v in out.items() if isinstance(v, dict)}, flush=True)
    # Save the results and print the mean over seeds.
    json.dump(res, open(OUT, "w"), indent=1)
    names = [k for k, v in res[str(SEEDS[0])].items() if isinstance(v, dict)]
    print("\nmean over seeds, hard windows (n per seed ~%d)" % np.mean([res[s]["hard_windows"] for s in res]))
    print(f"{'method':24s} top1   top3   mrr")
    for nme in names:
        f = lambda k: np.mean([res[s][nme][k] for s in res])
        sd = np.std([res[s][nme]["top1"] for s in res])
        print(f"{nme:24s} {f('top1'):.3f}±{sd:.3f}  {f('top3'):.3f}  {f('mrr'):.3f}")


if __name__ == "__main__":
    sys.exit(main())
