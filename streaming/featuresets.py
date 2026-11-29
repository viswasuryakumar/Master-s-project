"""Feature-set comparison on real BGL: which representation of the stream detects best?

  .venv/bin/python -m streaming.featuresets -> docs/bgl_featuresets_results.json

Feature sets (all computed per window of the last W parsed messages):
  severity   share of each log level
  numeric    duration, mean/max gap, message rate (log-scaled)
  templates  top-150 template frequencies + entropy + distinct count (online Drain)
  sequence   hashed template-bigram frequencies (event order within the window), 256 buckets
  semantic   LSA embedding (TF-IDF over template words -> 24-d SVD): mean and max over the window
  keyword    the current rule-style baseline (weighted error terms), thresholded
Identity (node id) is excluded everywhere: it hurt in earlier experiments.

One model type (HistGradientBoosting) and one protocol for all sets: fit on a sample of windows from
the first 56% of messages, tune the alarm threshold on windows from the next 14%, test on windows from
the final 30%. Window sizes 5 and 20 = how many messages the detector has seen (early detection).
"""
import json
import os
import sys
import time

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import precision_recall_curve

from streaming.bgl_real import CACHE, TOPK, TRAIN_FRAC, featurize, scores

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "bgl_featuresets_results.json")
WINDOWS, SEEDS = [5, 20], [42, 1, 2]
N_FIT, N_VAL, N_TEST, B_SEQ, D_SEM = 120000, 80000, 100000, 256, 24


def sequence_feats(t, ntpl):
    n, W = t.shape
    h = (t[:, :-1].astype(np.int64) * 1009 + t[:, 1:]) % B_SEQ
    out = np.zeros((n, B_SEQ), np.float32)
    np.add.at(out, (np.repeat(np.arange(n), W - 1), h.ravel()), 1.0)
    return out / (W - 1)


def semantic_feats(t, E):
    e = E[t]                                   # n x W x D
    return np.hstack([e.mean(1), e.max(1)]).astype(np.float32)


def best_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-9)
    return float(th[np.argmax(f)])


def recall_at_fa(y, p, fa=0.05):
    thr = np.quantile(p[y == 0], 1 - fa)
    return float((p[y == 1] > thr).mean())


def sample_starts(lo, hi, W, n, rng):
    st = np.arange(lo + rng.randint(W), hi - W, W)
    return rng.choice(st, min(n, len(st)), replace=False)


def build(d, starts, W, top, E, timing):
    t0 = time.perf_counter()
    F, y, kws = featurize(d, starts, W, top)
    timing["templates+severity+numeric"] = timing.get("templates+severity+numeric", 0) + time.perf_counter() - t0
    idx = starts[:, None] + np.arange(W)[None, :]
    t = d["tid"][idx]
    t0 = time.perf_counter()
    F["sequence"] = sequence_feats(t, d["ntpl"])
    timing["sequence"] = timing.get("sequence", 0) + time.perf_counter() - t0
    t0 = time.perf_counter()
    F["semantic"] = semantic_feats(t, E)
    timing["semantic"] = timing.get("semantic", 0) + time.perf_counter() - t0
    F["keyword"] = kws[:, None].astype(np.float32)
    return F, y


def main():
    d = dict(np.load(CACHE))
    N = len(d["tid"])
    split = int(N * TRAIN_FRAC)
    cut = int(split * 0.8)
    d["ntpl"], d["nlev"] = len(d["templates"]) + 1, len(d["levels"])
    # semantic embedding per template (id ntpl-1 is a pad row)
    tf = TfidfVectorizer(token_pattern=r"[A-Za-z]{2,}", lowercase=True).fit_transform(d["templates"])
    E = np.vstack([TruncatedSVD(D_SEM, random_state=0).fit_transform(tf), np.zeros((1, D_SEM))]).astype(np.float32)
    sets = {
        "keyword rule": ["keyword"], "severity": ["severity"], "numeric": ["numeric"],
        "templates": ["templates"], "sequence": ["sequence"], "semantic (LSA)": ["semantic"],
        "templates+severity+numeric (current streaming)": ["templates", "severity", "numeric"],
        "... + sequence": ["templates", "severity", "numeric", "sequence"],
        "... + semantic": ["templates", "severity", "numeric", "semantic"],
        "all five sets": ["templates", "severity", "numeric", "sequence", "semantic"],
    }
    res = {}
    for W in WINDOWS:
        for seed in SEEDS:
            rng = np.random.RandomState(seed)
            counts = np.bincount(d["tid"][:cut], minlength=d["ntpl"])
            top = np.argsort(-counts)[:TOPK]
            timing = {}
            parts = {}
            for nm, (lo, hi, n) in {"fit": (0, cut, N_FIT), "val": (cut, split, N_VAL), "test": (split, N, N_TEST)}.items():
                parts[nm] = build(d, sample_starts(lo, hi, W, n, rng), W, top, E, timing)
            (Ff, yf), (Fv, yv), (Ft, yt) = parts["fit"], parts["val"], parts["test"]
            r = {"test_alert_rate": float(yt.mean())}
            for name, groups in sets.items():
                Xf, Xv, Xt = (np.hstack([F[g] for g in groups]) for F in (Ff, Fv, Ft))
                m = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, random_state=seed).fit(Xf, yf)
                pv, pt = m.predict_proba(Xv)[:, 1], m.predict_proba(Xt)[:, 1]
                thr = best_threshold(yv, pv)
                r[name] = {**scores(yt, (pt >= thr).astype(int)), "recall_at_5pct_false_alarms": recall_at_fa(yt, pt),
                           "n_features": int(Xf.shape[1])}
            n_win = sum(len(p[1]) for p in parts.values())
            r["_extract_us_per_window"] = {k: 1e6 * v / n_win for k, v in timing.items()}
            res.setdefault(str(W), {})[str(seed)] = r
            print(f"W={W} seed={seed}: " + "  ".join(f"{k[:22]}: F1={v['f1']:.3f}" for k, v in r.items() if isinstance(v, dict) and "f1" in v), flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
    for W in res:
        print(f"\nW={W} (mean over seeds)")
        any_run = next(iter(res[W].values()))
        for n in [k for k in any_run if isinstance(any_run[k], dict) and "f1" in any_run[k]]:
            g = lambda k: np.mean([res[W][s][n][k] for s in res[W]])
            print(f"  {n:48s} F1={g('f1'):.3f} P={g('precision'):.3f} R={g('recall'):.3f} R@5%FA={g('recall_at_5pct_false_alarms'):.3f} nfeat={any_run[n]['n_features']}")
        tm = {k: np.mean([res[W][s]['_extract_us_per_window'][k] for s in res[W]]) for k in any_run['_extract_us_per_window']}
        print("  extraction cost (microseconds per window):", {k: round(v, 1) for k, v in tm.items()})


if __name__ == "__main__":
    sys.exit(main())
