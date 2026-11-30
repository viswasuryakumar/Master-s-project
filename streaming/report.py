"""Render docs/streaming_results.json into a markdown report body (tables) and a figure."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = json.load(open(os.path.join(ROOT, "docs", "streaming_results.json")))
A, WS = d["agg"], [str(w) for w in d["windows"]]


def m(W, cfg, k):
    """Look up a metric in the saved results.

    Args:
        W: window size (as a string key).
        cfg: configuration name.
        k: metric name.

    Returns:
        (mean, std) of the metric across seeds; mean is None when it is missing.
    """
    v = A[W][cfg][k]
    return v["mean"], v["std"]


def fmt(W, cfg, k, pct=False):
    """Format a metric as 'mean±std' with three decimals, or 'n/a' when it is missing.

    Args:
        W: window size (as a string key).
        cfg: configuration name.
        k: metric name.
        pct: not used.

    Returns:
        The formatted string.
    """
    mean, std = m(W, cfg, k)
    if mean is None:
        return "n/a"
    return f"{mean:.3f}±{std:.3f}"


rows = []
rows.append("### Table 1 - Same-hosts, later-time test (F1 / episode recall / median msgs to detect / false alarms per 1k)")
rows.append("| Window | Approach | F1 | Episode recall | Median latency (msgs) | False alarms /1k |")
rows.append("|---|---|---|---|---|---|")
for W in WS:
    for name, cfg in [("keyword rule (current)", "keyword"), ("streaming feature sets", "all")]:
        rows.append(f"| {W} | {name} | {fmt(W,cfg,'f1')} | {fmt(W,cfg,'episode_recall')} | "
                    f"{fmt(W,cfg,'median_latency_msgs')} | {fmt(W,cfg,'false_alarms_per_1k')} |")
rows.append("")
rows.append("### Table 2 - Unseen faulty hosts (F1)")
rows.append("| Window | keyword | all features | without identity | severity only | identity only |")
rows.append("|---|---|---|---|---|---|")
for W in WS:
    rows.append(f"| {W} | {fmt(W,'keyword_shift','f1')} | {fmt(W,'all_shift','f1')} | {fmt(W,'-identity_shift','f1')} | "
                f"{fmt(W,'severity_only_shift','f1')} | {fmt(W,'identity_only_shift','f1')} |")
rows.append("")
rows.append("### Table 3 - Feature-group ablation (F1 on later-time test, retrained without the group)")
rows.append("| Window | all | -identity | -severity | -templates | -numeric |")
rows.append("|---|---|---|---|---|---|")
for W in WS:
    rows.append(f"| {W} | " + " | ".join(fmt(W, c, 'f1') for c in ["all", "-identity", "-severity", "-templates", "-numeric"]) + " |")
rows.append("")
rows.append("### Table 4 - Split protocol (F1 of the same model)")
rows.append("| Window | random split of overlapping windows | chronological split |")
rows.append("|---|---|---|")
for W in WS:
    rows.append(f"| {W} | {fmt(W,'all_random_split','f1')} | {fmt(W,'all','f1')} |")
open(os.path.join(ROOT, "docs", "streaming_tables.md"), "w").write("\n".join(rows))

x = [int(w) for w in WS]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for cfg, lab in [("keyword", "keyword rule (current)"), ("all", "streaming features"),
                 ("-identity", "streaming, no host identity"), ("keyword_shift", "keyword, unseen hosts"),
                 ("all_shift", "streaming, unseen hosts"), ("-identity_shift", "no identity, unseen hosts")]:
    ys = [m(w, cfg, "f1")[0] for w in WS]
    ax[0].plot(x, ys, marker="o", label=lab, linestyle="--" if "shift" in cfg else "-")
ax[0].set_xlabel("messages observed in window"); ax[0].set_ylabel("F1"); ax[0].set_ylim(0, 1.02)
ax[0].set_xscale("log"); ax[0].legend(fontsize=7); ax[0].set_title("F1 vs. messages observed")
for cfg, lab in [("keyword", "keyword rule"), ("all", "streaming features")]:
    ax[1].plot(x, [m(w, cfg, "median_latency_msgs")[0] for w in WS], marker="o", label=lab)
ax[1].set_xlabel("messages observed in window"); ax[1].set_ylabel("median messages from onset to alarm")
ax[1].set_xscale("log"); ax[1].legend(fontsize=7); ax[1].set_title("Detection latency")
plt.tight_layout()
os.makedirs(os.path.join(ROOT, "docs", "streaming_figs"), exist_ok=True)
plt.savefig(os.path.join(ROOT, "docs", "streaming_figs", "f1_latency.png"), dpi=140)
print("\n".join(rows))
