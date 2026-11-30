"""What-if analysis for an LLM line-localiser: what would the pipeline score under ASSUMED LLM behaviour?

  .venv/bin/python -m streaming.llm_whatif -> docs/bgl_llm_whatif_results.json

This is NOT a measurement of any real LLM. A real LLM's accuracy and error rate are unknown, so we sweep
assumed values and measure what the surrounding checks add, on REAL BGL hard windows (test period,
alert lines <=25% of a 20-message window) with the REAL retrieval prior built from the training period.

Assumed LLM behaviour per window (parameters q and h are assumptions, not data):
  - with prob h it cites a line that does not exist or misquotes it -> invalid citation
  - else with prob q it picks a true alert line; otherwise it picks a wrong line:
      error_mode='random'   a random non-alert line (easy mistakes)
      error_mode='plausible' the non-alert line with the highest retrieval prior (a hard, plausible-looking mistake)
Pipelines compared (top-1 hit = chosen line is a labelled alert line):
  llm_alone              invalid citation counts as a miss
  +grounding             invalid citation detected (line must exist and be quoted exactly) -> fall back to retrieval pick
  +grounding+verify      also: if the cited line's message type was an alert < TAU of the time in training,
                         replace it with the retrieval pick (retrieval-augmented verification)
TAU is tuned on validation windows (55%-70% of the log) with a prior built from the first 55% only.
Measured references on the same windows: retrieval prior alone, keyword rule, random line.
"""
import json
import os
import sys

import numpy as np

from streaming.bgl_real import CACHE, TRAIN_FRAC

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "bgl_llm_whatif_results.json")
W, SEEDS, N_WIN, TAU = 20, [42, 1, 2], 20000, 0.5
QS, HS = [0.2, 0.4, 0.6, 0.8, 1.0], [0.0, 0.1, 0.3]


def make_prior(d, upto):
    V = len(d["templates"]) + 1
    cnt = np.bincount(d["tid"][:upto], minlength=V).astype(float)
    alr = np.bincount(d["tid"][:upto][d["y"][:upto] == 1], minlength=V).astype(float)
    g = alr.sum() / cnt.sum()
    return (alr + 2 * g) / (cnt + 2)


def hard_windows(d, lo, hi, rng, n_keep):
    st = np.arange(lo + rng.randint(W), hi - W, W)
    st = rng.choice(st, min(10 * n_keep, len(st)), replace=False)
    idx = st[:, None] + np.arange(W)[None, :]
    yl = d["y"][idx]
    hard = (yl.sum(1) >= 1) & (yl.mean(1) <= 0.25)
    return idx[hard][:n_keep], yl[hard][:n_keep]


def evaluate_assumed(d, prior, idx, yl, rng, tau, mode, h, q):
    n = len(yl)
    rows = np.arange(n)
    pr = prior[d["tid"][idx]]
    ret_pick = (pr + rng.rand(n, W) * 1e-6).argmax(1)
    ret_hit = yl[rows, ret_pick].astype(float)
    alert_pick = np.array([rng.choice(np.flatnonzero(r)) for r in yl])
    if mode == "random":
        wrong = np.array([rng.choice(np.flatnonzero(r == 0)) for r in yl])
    else:
        wrong = (np.where(yl == 0, pr, -1) + rng.rand(n, W) * 1e-6).argmax(1)
    halluc = rng.rand(n) < h
    pick = np.where(rng.rand(n) < q, alert_pick, wrong)
    hit_llm = yl[rows, pick].astype(float)
    use_ret = halluc | (pr[rows, pick] < tau)
    return {"llm_alone": float(np.where(halluc, 0.0, hit_llm).mean()),
            "+grounding": float(np.where(halluc, ret_hit, hit_llm).mean()),
            "+grounding+verify": float(np.where(use_ret, ret_hit, hit_llm).mean()),
            "verify_replaced_frac": float(use_ret.mean()), "retrieval": float(ret_hit.mean())}


TAUS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]


def main():
    d = dict(np.load(CACHE))
    N = len(d["tid"])
    split = int(N * TRAIN_FRAC)
    t_lo = int(N * 0.55)
    prior_val, prior_test = make_prior(d, t_lo), make_prior(d, split)   # no label overlap with tuning/test windows
    res = {}
    for seed in SEEDS:
        rng = np.random.RandomState(seed)
        # 1) tune TAU on validation windows (55%-70% of the log) using a prior built from the first 55% only
        vidx, vyl = hard_windows(d, t_lo, split, rng, 10000)
        def val_score(tau):
            return np.mean([evaluate_assumed(d, prior_val, vidx, vyl, rng, tau, "plausible", 0.1, q)["+grounding+verify"] for q in (0.4, 0.6, 0.8)])
        tau = max(TAUS, key=val_score)
        # 2) evaluate on test windows (last 30%) with the prior from the first 70%
        idx, yl = hard_windows(d, split, N, rng, N_WIN)
        n = len(yl)
        pr = prior_test[d["tid"][idx]]
        kw_pick = (d["kw"][d["tid"][idx]].astype(float) + rng.rand(n, W) * 1e-6).argmax(1)
        base = {"random": float(yl[np.arange(n), rng.randint(W, size=n)].mean()),
                "keyword": float(yl[np.arange(n), kw_pick].mean()), "windows": int(n), "tau_tuned_on_validation": float(tau)}
        r = {"baselines": base, "sweep": {}}
        for mode in ("random", "plausible"):
            for h in HS:
                for q in QS:
                    r["sweep"][f"{mode}|h={h}|q={q}"] = evaluate_assumed(d, prior_test, idx, yl, rng, tau, mode, h, q)
        base["retrieval"] = r["sweep"]["random|h=0.0|q=1.0"]["retrieval"]
        res[str(seed)] = r
    json.dump(res, open(OUT, "w"), indent=1)
    avg = lambda f: np.mean([f(res[s]) for s in res])
    b = {k: round(avg(lambda r: r["baselines"][k]), 3) for k in ("random", "keyword", "retrieval", "windows", "tau_tuned_on_validation")}
    print("measured baselines on the same hard windows:", b, "| tau per seed:", [res[s]["baselines"]["tau_tuned_on_validation"] for s in res])
    for mode in ("random", "plausible"):
        print(f"\nassumed LLM error mode = {mode}: top-1 hit (llm_alone / +grounding / +grounding+verify) [share of picks overridden by verify]")
        for h in HS:
            print(f"  hallucination rate h={h}")
            for q in QS:
                k = f"{mode}|h={h}|q={q}"
                v = {m: avg(lambda r: r["sweep"][k][m]) for m in ("llm_alone", "+grounding", "+grounding+verify", "verify_replaced_frac")}
                print(f"    q={q:.1f}: {v['llm_alone']:.3f} / {v['+grounding']:.3f} / {v['+grounding+verify']:.3f}  [{v['verify_replaced_frac']:.2f}]")


if __name__ == "__main__":
    sys.exit(main())
