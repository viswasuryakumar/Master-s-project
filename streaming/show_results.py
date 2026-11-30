"""Print the saved results as readable tables, instantly (reads docs/*.json; nothing is re-computed).

  .venv/bin/python -m streaming.show_results            # everything
  .venv/bin/python -m streaming.show_results split      # one section: split | identity | features | recall | latency | locate | logchunks

To re-compute a section, run the script named in its heading (each prints its own table when it finishes).
"""
import json
import os
import sys

import numpy as np

DOCS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")
load = lambda n: json.load(open(os.path.join(DOCS, n)))
mean = lambda xs: float(np.mean(xs))


def head(t):
    """Print a section heading framed by lines of '=' signs.

    Args:
        t: heading text.
    """
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


def split():
    """Print how the way the data is split changes F1 (from docs/bgl_real_results.json).

    Columns: window size, keyword rule, model with a time split, model with a shuffled split.
    """
    head("1. Does the way you split the data change the answer?   (re-run: streaming.bgl_real run)")
    runs = load("bgl_real_results.json")["runs"]
    print(f"{'window':>7} {'keyword rule':>14} {'model, time split':>19} {'model, shuffled split':>23}")
    for W, seeds in runs.items():
        f = lambda c: mean([seeds[s][c]["f1"] for s in seeds])
        print(f"{W:>7} {f('keyword'):>14.3f} {f('all'):>19.3f} {f('all_random_split'):>23.3f}")
    print("score = F1 (0 to 1). A shuffled split looks great because near-identical messages sit in both halves.")


def identity():
    """Print the machine-identity check (from docs/bgl_identity_results.json).

    Columns: window size and F1 with numeric machine id, with one-hot machine id, and without it.
    """
    head("2. Does 'which machine sent it' help or hurt?   (re-run: streaming.bgl_identity)")
    r = load("bgl_identity_results.json")
    cols = ["all_numeric_id", "all_onehot_id", "no_identity"]
    print(f"{'window':>7} {'with machine id':>17} {'id one-hot':>12} {'WITHOUT machine id':>20}")
    for W, seeds in r.items():
        print(f"{W:>7} " + " ".join(f"{mean([seeds[s][c]['f1'] for s in seeds]):>{w}.3f}" for c, w in zip(cols, (17, 12, 20))))


def features():
    """Print the feature-set comparison (from docs/bgl_featuresets_results.json).

    Columns: feature set, F1 at 5 and 20 messages, and recall at 5% false alarms at 5 messages.
    """
    head("3. Which kinds of information detect best?   (re-run: streaming.featuresets, ~15 min)")
    r = load("bgl_featuresets_results.json")
    names = [k for k, v in next(iter(next(iter(r.values())).values())).items() if isinstance(v, dict) and "f1" in v]
    print(f"{'feature set':50s} {'F1 @5':>7} {'F1 @20':>8} {'recall@5%FA @5':>16}")
    for n in names:
        f = lambda W, k: mean([r[W][s][n][k] for s in r[W]])
        print(f"{n:50s} {f('5','f1'):>7.3f} {f('20','f1'):>8.3f} {f('5','recall_at_5pct_false_alarms'):>16.3f}")


def recall():
    """Print the alarm-cutoff tuning table (from docs/bgl_recall_results.json) for 20-message windows.

    Columns: variant, F1, precision and recall.
    """
    head("4. Tuning the alarm cutoff   (re-run: streaming.bgl_recall)")
    r = load("bgl_recall_results.json")["20"]
    names = [k for k, v in next(iter(r.values())).items() if isinstance(v, dict)]
    print(f"{'variant':16s} {'F1':>6} {'precision':>10} {'recall':>8}")
    for n in names:
        f = lambda k: mean([r[s][n][k] for s in r])
        print(f"{n:16s} {f('f1'):>6.3f} {f('precision'):>10.3f} {f('recall'):>8.3f}")


def latency():
    """Print alarm speed and false alarms (from docs/bgl_latency_results.json).

    Columns: detector, share of alert episodes caught, median messages to the alarm, and false
    alarms per 1,000 quiet windows.
    """
    head("5. Alarm speed and false alarms   (re-run: streaming.bgl_latency)")
    r = load("bgl_latency_results.json")
    print(f"{'detector':24s} {'episodes caught':>16} {'median msgs to alarm':>22} {'false alarms /1k quiet':>24}")
    for n in ("keyword", "streaming_all", "streaming_no_identity"):
        f = lambda k: mean([r[s][n][k] for s in r if r[s][n][k] is not None])
        print(f"{n:24s} {f('detected'):>16.0%} {f('median_latency_msgs'):>22.1f} {f('false_alarms_per_1k_quiet_windows'):>24.0f}")


def locate():
    """Print the responsible-line results for BGL (from docs/bgl_localize_results.json and
    docs/bgl_retrieval_results.json).

    Columns: method, share where the right line is first, share where it is in the top 3, and how
    much the alarm score drops when the picked line is removed; then the similar-window retrieval
    results.
    """
    head("6. Which line is responsible? BGL hard cases   (re-run: streaming.localize, then streaming.retrieve_windows)")
    r = load("bgl_localize_results.json")
    print(f"{'method':16s} {'right line first':>17} {'in top 3':>9} {'alarm-score drop if line removed':>34}")
    for m in ("random", "last_line", "rarest", "keyword", "retrieval"):
        f = lambda k: mean([r[s][m]["hard"][k] for s in r])
        d = mean([r[s][m]["deletion_mean_score_drop_hard"] for s in r])
        print(f"{m:16s} {f('top1'):>17.0%} {f('top3'):>9.0%} {d:>34.3f}")
    print(f"{'true alert line':16s} {'':>17} {'':>9} {mean([r[s]['oracle']['deletion_mean_score_drop_hard'] for s in r]):>34.3f}")
    rr = load("bgl_retrieval_results.json")
    print("\nsimilar-window retrieval (picks right line first): " + ", ".join(
        f"{m}={mean([rr[s][m]['top1'] for s in rr]):.1%}" for m in ("global_prior", "window_retrieval_k5", "window_retrieval_k20", "window_retrieval_k50")))


def logchunks():
    """Print the responsible-line results on build logs (from docs/logchunks_results.json and
    docs/logchunks_results_by_repo.json).

    Columns: method, right line first with a time split, right line first on unseen projects, and
    the median share of the log read before the first labelled line.
    """
    head("7. Same question on real build logs (LogChunks)   (re-run: streaming.logchunks_eval, and ... repo)")
    a, b = load("logchunks_results.json"), load("logchunks_results_by_repo.json")
    print(f"{'method':12s} {'time split':>11} {'unseen projects':>16} {'share of log read (unseen)':>28}")
    for m in ("random", "last_line", "keyword", "rarest", "retrieval"):
        print(f"{m:12s} {mean([a[s][m]['top1'] for s in a]):>11.1%} {mean([b[s][m]['top1'] for s in b]):>16.1%} {mean([b[s][m]['read_share'] for s in b]):>28.2%}")


SECTIONS = {"split": split, "identity": identity, "features": features, "recall": recall, "latency": latency,
            "locate": locate, "logchunks": logchunks}

if __name__ == "__main__":
    for k in (sys.argv[1:] or SECTIONS):
        SECTIONS[k]()
