"""Real cloud-style logs: Hadoop (Loghub, 5-machine cluster, WordCount/PageRank with injected faults).

Labels are per APPLICATION (Normal vs machine down / network disconnection / disk full), so every
window of a faulty application is labeled anomalous, even before the fault was injected. This
makes labels noisy; keep that in mind when reading results.

Validation: leave-one-cluster-run-out (group = application_<clusterTimestamp>), so every test
fold is a run the model never saw. Compared with a random split of windows (leakage check).
Metrics are macro-F1 and balanced accuracy because ~80% of windows are anomalous.

  .venv/bin/python -m streaming.hadoop_real  -> docs/hadoop_real_results.json
"""
import json
import os
import re

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score

from streaming.bgl_real import KEYWORDS, featurize, kw_score, stack
from streaming.drain import DrainLite

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "data", "cloud", "Hadoop")
OUT = os.path.join(ROOT, "docs", "hadoop_real_results.json")
LINE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),(\d{3}) (\w+) \[([^\]]*)\] ([^:]+): ?(.*)$")
WINDOWS, SEEDS, TOPK_H = [10, 50], [42, 1, 2], 100
GROUPS = ["identity", "severity", "templates", "numeric"]


def read_labels():
    """Read the Hadoop label file.

    Parses abnormal_label.txt: every line starting with '+ application_' belongs to the most recent
    heading (Normal, Machine down, Network disconnection or Disk full).

    Returns:
        Dict mapping application id to its label heading.
    """
    lab, cur = {}, None
    for line in open(os.path.join(BASE, "abnormal_label.txt"), encoding="latin-1"):
        line = line.strip().replace("\r", "")
        if line.startswith("###") or not line:
            continue
        if line.startswith("+ application_"):
            lab[line[2:]] = cur
        elif line.endswith(":"):
            cur = line[:-1]
    return lab


def load():
    """Load all labelled Hadoop applications into message arrays.

    For each application folder, reads every container log, keeps the lines that match the log
    format (timestamp, level, logger, message), merges the containers' lines in time order, mines
    message types online, and labels every message 0 (normal application) or 1 (faulty application).

    Returns:
        (arrays, application_ids, labels, spans): the message arrays as a dict, the sorted
        application ids, the label of each application, and for each application index its
        (start, end) positions in the arrays.
    """
    import datetime as dt
    labels = read_labels()
    drain, nodes, levels = DrainLite(), {}, {}
    cols = {k: [] for k in ("tid", "lvl", "node", "ts", "y", "app")}
    apps = sorted(labels)
    spans = {}
    for ai, app in enumerate(apps):
        msgs = []
        folder = os.path.join(BASE, app)
        for fn in sorted(os.listdir(folder)):
            for raw in open(os.path.join(folder, fn), encoding="latin-1"):
                m = LINE.match(raw.rstrip("\r\n"))
                if not m:
                    continue
                t = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp() + int(m.group(2)) / 1000
                msgs.append((t, m.group(3), fn, m.group(5) + " " + m.group(6)))
        msgs.sort(key=lambda x: x[0])
        s = len(cols["tid"])
        for t, lv, fn, content in msgs:
            cols["tid"].append(drain.add(content))
            cols["lvl"].append(levels.setdefault(lv, len(levels)))
            cols["node"].append(nodes.setdefault(fn, len(nodes)))
            cols["ts"].append(t)
            cols["y"].append(0 if labels[app] == "Normal" else 1)
            cols["app"].append(ai)
        spans[ai] = (s, len(cols["tid"]))
    d = {k: np.array(v, np.float64 if k == "ts" else np.int32) for k, v in cols.items()}
    d["y"] = d["y"].astype(np.int8)
    d["kw"] = np.array([kw_score(drain.template_text(c)) for c in range(len(drain.templates))], np.int16)
    d["ntpl"], d["nlev"] = len(drain.templates) + 1, len(levels)
    return d, apps, labels, spans


def windows(spans, W):
    """List non-overlapping windows that stay inside one application.

    Args:
        spans: dict mapping application index to its (start, end) message positions.
        W: window size in messages.

    Returns:
        Array of (window start position, application index) pairs.
    """
    out = []
    for ai, (s, e) in spans.items():
        for st in range(s, e - W + 1, W):
            out.append((st, ai))
    return np.array(out)


def main():
    """Evaluate the keyword rule and the feature-set model on Hadoop with leave-one-cluster-run-out.

    Steps:
        1. Load all applications and group them by the cluster run they belong to.
        2. For each window size, build feature rows from non-overlapping windows inside each
           application.
        3. For each cluster run, train on the other runs and test on the held-out one, for the
           keyword rule, the model, and the model without node identity.
        4. Report macro-F1, balanced accuracy, false alarms on normal applications and the number
           of messages to the first alarm in faulty applications, plus a random-split leakage check.
        5. Write docs/hadoop_real_results.json.
    """
    # Load all applications and group them by the cluster run they belong to.
    d, apps, labels, spans = load()
    group = np.array([int(a.split("_")[1]) for a in apps])
    ug = sorted(set(group))
    print("messages", len(d["tid"]), "templates", d["ntpl"] - 1, "apps", len(apps),
          "normal apps", sum(1 for a in apps if labels[a] == "Normal"))
    res = {}
    # For each window size, build feature rows from non-overlapping windows inside each application.
    for W in WINDOWS:
        ws = windows(spans, W)
        starts, wapp = ws[:, 0], ws[:, 1]
        top = np.argsort(-np.bincount(d["tid"], minlength=d["ntpl"]))[:TOPK_H]
        import streaming.bgl_real as br
        br.TOPK = TOPK_H
        F, y, kws = featurize(d, starts, W, top)
        wg = group[wapp]
        preds = {k: np.zeros(len(y), int) for k in ("keyword", "all", "no_identity", "all_anomalous")}
        preds["all_anomalous"][:] = 1
        # Leave one cluster run out: train on the other runs, test on the held-out one.
        for g in ug:
            te = wg == g
            tr = ~te
            if y[tr].min() == y[tr].max():
                continue
            thr = max(range(1, 15), key=lambda t: f1_score(y[tr], (kws[tr] >= t).astype(int), average="macro", zero_division=0))
            preds["keyword"][te] = (kws[te] >= thr).astype(int)
            for name, gr in (("all", GROUPS), ("no_identity", GROUPS[1:])):
                m = RandomForestClassifier(100, min_samples_leaf=3, n_jobs=-1, random_state=0, class_weight="balanced")
                m.fit(stack(F, gr)[tr], y[tr])
                preds[name][te] = m.predict(stack(F, gr)[te])
        r = {"windows": int(len(y)), "anomalous_rate": float(y.mean())}
        # Window-level metrics plus per-application results (false alarms on normal runs, first alarm).
        for k, p in preds.items():
            normal_apps = np.isin(wapp, [i for i, a in enumerate(apps) if labels[a] == "Normal"])
            lat = []
            for ai in np.unique(wapp):
                if labels[apps[ai]] == "Normal":
                    continue
                sel = np.flatnonzero((wapp == ai) & (p == 1))
                lat.append(int(starts[sel[0]] + W - spans[ai][0]) if len(sel) else None)
            found = [x for x in lat if x is not None]
            r[k] = {"macro_f1": f1_score(y, p, average="macro", zero_division=0),
                    "balanced_acc": balanced_accuracy_score(y, p),
                    "false_alarm_rate_on_normal_apps": float(p[normal_apps].mean()),
                    "faulty_apps_detected": len(found) / len(lat),
                    "median_msgs_to_first_alarm": float(np.median(found)) if found else None}
        # leakage check: random window split instead of leave-run-out
        accs = []
        for seed in SEEDS:
            rng = np.random.RandomState(seed)
            msk = rng.rand(len(y)) < 0.6
            m = RandomForestClassifier(100, min_samples_leaf=3, n_jobs=-1, random_state=seed, class_weight="balanced")
            m.fit(stack(F, GROUPS)[msk], y[msk])
            p = m.predict(stack(F, GROUPS)[~msk])
            accs.append((f1_score(y[~msk], p, average="macro"), balanced_accuracy_score(y[~msk], p)))
        r["random_split"] = {"macro_f1": float(np.mean([a[0] for a in accs])), "balanced_acc": float(np.mean([a[1] for a in accs]))}
        res[str(W)] = r
        print(W, json.dumps(r, indent=1, default=float), flush=True)
    json.dump(res, open(OUT, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
