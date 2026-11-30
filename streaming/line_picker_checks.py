"""What do grounding and verification checks add to a line picker?

  .venv/bin/python -m streaming.line_picker_checks -> docs/bgl_line_picker_results.json

Works on hard BGL windows from the test period (alert lines are at most 25% of a 20-message window),
using the retrieval prior (past alert rate per message type) learned from the training period.
The line picker is fixed at q = 0.4 (constant Q: probability that it chooses a labelled alert line;
otherwise it chooses a wrong line) and h = 0.3 (constant H: probability that its citation is invalid:
the cited line does not exist or is misquoted). Wrong picks are either
  mode='random'     a random non-alert line, or
  mode='plausible'  the non-alert line with the highest past alert rate (a harder mistake).
Pipelines compared (top-1 hit = the chosen line is a labelled alert line):
  picker_alone       an invalid citation counts as a miss
  +grounding         an invalid citation is detected (the line must exist and be quoted exactly)
                     and replaced by the retrieval pick
  +grounding+verify  also replaces picks whose message type was an alert less than TAU of the
                     time in training (retrieval-based verification)
TAU is tuned on validation windows (55%-70% of the log) with a prior built from the first 55% only.
Reference hit rates on the same windows: retrieval prior alone, keyword rule, random line.
"""
import json
import os
import sys

import numpy as np

from streaming.bgl_real import CACHE, TRAIN_FRAC

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "bgl_line_picker_results.json")
W, SEEDS, N_WIN, TAU = 20, [42, 1, 2], 20000, 0.5
# The line picker's fixed settings: Q = chance it picks a labelled alert line, H = chance its citation is invalid.
Q, H = 0.4, 0.3
MODES = ("random", "plausible")


def make_prior(d, upto):
    """Learn how likely each message type is to be an alert, from the first `upto` messages.

    Counts the occurrences and the alert occurrences of every type, smoothed with the overall alert
    rate (worth 2 pseudo-observations) so rare types stay near the average.

    Args:
        d: dict of cached log arrays.
        upto: number of messages from the start of the log to learn from.

    Returns:
        Array where entry i is the estimated alert rate of message type i.
    """
    V = len(d["templates"]) + 1
    cnt = np.bincount(d["tid"][:upto], minlength=V).astype(float)
    alr = np.bincount(d["tid"][:upto][d["y"][:upto] == 1], minlength=V).astype(float)
    g = alr.sum() / cnt.sum()
    return (alr + 2 * g) / (cnt + 2)


def hard_windows(d, lo, hi, rng, n_keep):
    """Pick 'hard' windows at random: those where only a few lines are the real problem.

    A window is hard if it has at least one alert line and at most 25% of its lines are alerts.

    Args:
        d: dict of cached log arrays.
        lo, hi: period of the log to pick from.
        rng: numpy RandomState.
        n_keep: maximum number of windows to return.

    Returns:
        (idx, yl): message positions of each window (windows x W) and the 0/1 alert labels of the
        same shape.
    """
    st = np.arange(lo + rng.randint(W), hi - W, W)
    st = rng.choice(st, min(10 * n_keep, len(st)), replace=False)
    idx = st[:, None] + np.arange(W)[None, :]
    yl = d["y"][idx]
    hard = (yl.sum(1) >= 1) & (yl.mean(1) <= 0.25)
    return idx[hard][:n_keep], yl[hard][:n_keep]


def evaluate_picker(d, prior, idx, yl, rng, tau, mode, h, q):
    """Hit rate of a line picker with accuracy q and invalid-citation rate h, with and without checks.

    For each window: with probability h the citation is invalid; otherwise the picker chooses a
    labelled alert line with probability q, and a wrong line otherwise (a random non-alert line, or
    the non-alert line with the highest past alert rate, depending on `mode`). The function measures
    the share of windows where the chosen line is a labelled alert line, for: the picker alone; plus
    a grounding check (invalid citations fall back to the retrieval pick); plus verification (also
    replace picks whose message type's past alert rate is below `tau`).

    Args:
        d: dict of cached log arrays.
        prior: past alert rate per message type.
        idx, yl: window positions and alert labels from hard_windows.
        rng: numpy RandomState.
        tau: verification cutoff on the past alert rate.
        mode: 'random' or 'plausible' (style of the picker's wrong picks).
        h: probability that the citation is invalid.
        q: probability of choosing a labelled alert line when the citation is valid.

    Returns:
        Dict with picker_alone, +grounding, +grounding+verify, verify_replaced_frac and retrieval.
    """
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
    invalid = rng.rand(n) < h
    pick = np.where(rng.rand(n) < q, alert_pick, wrong)
    hit_picked = yl[rows, pick].astype(float)
    use_ret = invalid | (pr[rows, pick] < tau)
    return {"picker_alone": float(np.where(invalid, 0.0, hit_picked).mean()),
            "+grounding": float(np.where(invalid, ret_hit, hit_picked).mean()),
            "+grounding+verify": float(np.where(use_ret, ret_hit, hit_picked).mean()),
            "verify_replaced_frac": float(use_ret.mean()), "retrieval": float(ret_hit.mean())}


TAUS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]


def main():
    """Evaluate the grounding and verification checks and write docs/bgl_line_picker_results.json.

    Steps:
        1. Build two retrieval priors: one from the first 55% of the log (for tuning) and one from
           the first 70% (for testing), so neither overlaps the windows it is applied to.
        2. For each seed, tune the verification cutoff on validation windows (55% to 70% of the log).
        3. Evaluate on hard test windows (last 30%) with q = 0.4 and h = 0.3 (constants Q and H), for
           each wrong-pick style.
        4. Print the measured baselines (random, keyword rule, retrieval) and the hit rates of the pipelines.
    """
    # Load data. The retrieval prior used for tuning and for testing never overlaps the windows it is applied to.
    d = dict(np.load(CACHE))
    N = len(d["tid"])
    split = int(N * TRAIN_FRAC)
    t_lo = int(N * 0.55)
    prior_val, prior_test = make_prior(d, t_lo), make_prior(d, split)   # no label overlap with tuning/test windows
    res = {}
    for seed in SEEDS:
        rng = np.random.RandomState(seed)
        # Tune the verification cutoff on validation windows (55%-70% of the log).
        vidx, vyl = hard_windows(d, t_lo, split, rng, 10000)
        def val_score(tau):
            """Average verified hit rate on the validation windows for a candidate cutoff.

            Uses q = 0.4 and h = 0.3 (constants Q and H) and the 'plausible' wrong-pick style, and is used
            to choose the verification cutoff tau.

            Args:
                tau: candidate verification cutoff.

            Returns:
                Hit rate of the grounded and verified pipeline at that cutoff.
            """
            return evaluate_picker(d, prior_val, vidx, vyl, rng, tau, "plausible", H, Q)["+grounding+verify"]
        tau = max(TAUS, key=val_score)
        # Evaluate on hard test windows (last 30%) with the prior built from the first 70%.
        idx, yl = hard_windows(d, split, N, rng, N_WIN)
        n = len(yl)
        pr = prior_test[d["tid"][idx]]
        kw_pick = (d["kw"][d["tid"][idx]].astype(float) + rng.rand(n, W) * 1e-6).argmax(1)
        base = {"random": float(yl[np.arange(n), rng.randint(W, size=n)].mean()),
                "keyword": float(yl[np.arange(n), kw_pick].mean()), "windows": int(n), "tau_tuned_on_validation": float(tau)}
        r = {"baselines": base, "picks": {}}
        # Evaluate the picker (fixed q and h) for each wrong-pick style.
        for mode in MODES:
            r["picks"][mode] = evaluate_picker(d, prior_test, idx, yl, rng, tau, mode, H, Q)
        base["retrieval"] = r["picks"]["random"]["retrieval"]
        res[str(seed)] = r
    # Save the results and print the tables.
    json.dump(res, open(OUT, "w"), indent=1)
    avg = lambda f: np.mean([f(res[s]) for s in res])
    b = {k: round(avg(lambda r: r["baselines"][k]), 3) for k in ("random", "keyword", "retrieval", "windows", "tau_tuned_on_validation")}
    print("measured baselines on the same hard windows:", b, "| tau per seed:", [res[s]["baselines"]["tau_tuned_on_validation"] for s in res])
    print(f"\npicker with q = {Q} and h = {H}: top-1 hit rate on the hard test windows")
    print(f"{'wrong-pick style':18s} {'picker_alone':>13s} {'+grounding':>11s} {'+grounding+verify':>18s} {'picks overridden by verify':>27s}")
    for mode in MODES:
        v = {m: avg(lambda r: r["picks"][mode][m]) for m in ("picker_alone", "+grounding", "+grounding+verify", "verify_replaced_frac")}
        print(f"{mode:18s} {v['picker_alone']:>13.3f} {v['+grounding']:>11.3f} {v['+grounding+verify']:>18.3f} {v['verify_replaced_frac']:>27.2f}")

if __name__ == "__main__":
    sys.exit(main())
