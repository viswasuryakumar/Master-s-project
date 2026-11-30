"""Compare the current keyword/window approach with streaming feature-set detection.

Run from the repo root:  .venv/bin/python -m streaming.experiment
Writes docs/streaming_results.json and figures under docs/streaming_figs/.
"""
import json
import os
import re
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score

from streaming.fault_streams import make_streams

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = [42, 1, 2, 3, 4]
WINDOWS = [5, 10, 20, 40]
STEP = 3
TRAIN_SLOTS = 6                       # chronological: first 6 of 10 slots train, rest test
KEYWORDS = {"error": 2, "fail": 2, "fatal": 3, "critical": 3, "exception": 2, "corrupt": 2,
            "fault": 2, "unable": 1, "panic": 3, "timeout": 1, "denied": 1}   # same as bgl_demo
LEVELS = {"INFO": 0, "WARN": 1, "ERROR": 2}
MASKS = [(re.compile(r"\b10\.\d+\.\d+\.\d+\b"), "<ip>"), (re.compile(r"\b[0-9a-f]{8}\b"), "<hex>"),
         (re.compile(r"\d+"), "<n>")]
MS = re.compile(r"(\d+)ms")


def template(text):
    """Mask variable parts of a message so similar messages share one template.

    Replaces IP addresses, 8-digit hex values and other numbers with the tokens <ip>, <hex> and <n>.

    Args:
        text: raw message text.

    Returns:
        The masked text.
    """
    for rx, rep in MASKS:
        text = rx.sub(rep, text)
    return text


def keyword_score(text):
    """Score a message by the error words it contains.

    Args:
        text: message text.

    Returns:
        Sum of the weights of the KEYWORDS found in the lower-cased text (0 if none).
    """
    low = text.lower()
    return sum(w for k, w in KEYWORDS.items() if k in low)


def prep(host, vocab):
    """Convert one host's messages into per-message arrays so windows are cheap slices.

    Args:
        host: dict from make_streams (message text, time, fault flags).
        vocab: dict mapping masked template text to an id (built from the training slots).

    Returns:
        (templates, template_ids, severity_codes, latency_ms, keyword_scores). Template id
        len(vocab) means 'unseen template'; latency is nan when a message has no latency.
    """
    tpls = [template(t) for t in host["text"]]
    tid = np.array([vocab.get(t, len(vocab)) for t in tpls])           # last id = unseen template
    lvl = np.array([LEVELS[t.split(" ", 1)[0]] for t in host["text"]])
    ms = np.array([float(m.group(1)) if (m := MS.search(t)) else np.nan for t in host["text"]])
    kw = np.array([keyword_score(t) for t in host["text"]])
    return tpls, tid, lvl, ms, kw


GROUPS = ["identity", "severity", "templates", "numeric"]


def window_features(h, a, b, tid, lvl, ms, kw, ts, V):
    """Describe messages a..b (inclusive) of one host as four feature groups.

    Groups: identity (the host id), severity (share of INFO, WARN, ERROR), templates (share of
    each known template, one slot for unseen templates, plus the entropy of the mix) and numeric
    (latency mean and maximum, share of messages that carry a latency, and the mean and minimum
    gap between messages).

    Args:
        h: host id.
        a, b: first and last message position of the window.
        tid, lvl, ms, kw, ts: per-message arrays from prep (template id, severity, latency,
            keyword score, time).
        V: number of known templates.

    Returns:
        Dict of feature lists by group name.
    """
    t, l, m = tid[a:b + 1], lvl[a:b + 1], ms[a:b + 1]
    cnt = np.bincount(t, minlength=V + 1).astype(float)
    p = cnt[cnt > 0] / cnt.sum()
    lat = m[~np.isnan(m)]
    gaps = np.diff(ts[a:b + 1])
    return {
        "identity": [h],
        "severity": list(np.bincount(l, minlength=3) / len(l)),
        "templates": list(cnt / len(t)) + [-(p * np.log(p)).sum()],   # bag + entropy (+ unseen share)
        "numeric": [lat.mean() if len(lat) else 0, lat.max() if len(lat) else 0, len(lat) / len(l),
                    gaps.mean() if len(gaps) else 0, gaps.min() if len(gaps) else 0],
    }


def build(hosts, vocab, W, train_slots):
    """Cut every host's stream into windows ending every STEP messages and describe each one.

    Args:
        hosts: list of host streams from make_streams.
        vocab: template vocabulary from the training slots.
        W: window size in messages.
        train_slots: number of slots (blocks of messages) counted as training time.

    Returns:
        (feature_groups, labels, split, host_ids, window_ends, episode_ids, keyword_scores).
        A window's label is 1 if its last message belongs to a fault episode; split is 0 for
        training time and 1 for later time.
    """
    V = len(vocab)
    feats = {g: [] for g in GROUPS}
    y, split, host_id, end_idx, ep, kws = [], [], [], [], [], []
    for hd in hosts:
        tpls, tid, lvl, ms, kw = prep(hd, vocab)
        boundary = train_slots * hd["slot_len"]
        for b in range(W - 1, len(tid), STEP):
            f = window_features(hd["host"], b - W + 1, b, tid, lvl, ms, kw, hd["ts"], V)
            for g in GROUPS:
                feats[g].append(f[g])
            y.append(int(hd["fault"][b])); ep.append(int(hd["episode"][b]))
            split.append(0 if b < boundary else 1)
            host_id.append(hd["host"]); end_idx.append(b)
            kws.append(int(kw[b - W + 1:b + 1].sum()))
    out = {g: np.array(v, float) for g, v in feats.items()}
    return out, np.array(y), np.array(split), np.array(host_id), np.array(end_idx), np.array(ep), np.array(kws)


def episode_metrics(hosts, pred, y, ep, host_id, end_idx, mask):
    """Measure detection of fault episodes by a set of window predictions.

    Args:
        hosts: list of host streams (used to find when each episode starts).
        pred: 0/1 prediction per window.
        y: true 0/1 label per window.
        ep: episode id per window (-1 outside episodes).
        host_id: host of each window (kept for reference).
        end_idx: position at which each window ends.
        mask: boolean selector of the windows to evaluate (for example the test period).

    Returns:
        Dict with the number of episodes, the share detected, the median number of messages from
        the episode start to the first alarm, and false alarms per 1,000 normal windows.
    """
    onsets = {}
    for hd in hosts:
        for e in np.unique(hd["episode"]):
            if e >= 0:
                onsets[e] = int(np.argmax(hd["episode"] == e))
    detected, lat = 0, []
    eps = set(ep[mask & (y == 1)])
    for e in eps:
        sel = mask & (ep == e) & (pred == 1)
        if sel.any():
            detected += 1
            lat.append(int(end_idx[sel].min()) - onsets[e])
    normal = mask & (y == 0)
    return {"episodes": len(eps), "episode_recall": detected / max(1, len(eps)),
            "median_latency_msgs": float(np.median(lat)) if lat else None,
            "false_alarms_per_1k": 1000 * float(pred[normal].mean())}


def clf_scores(y, pred):
    """Compute F1, precision and recall for 0/1 predictions.

    Args:
        y: true 0/1 labels.
        pred: predicted 0/1 labels.

    Returns:
        Dict with keys f1, precision and recall.
    """
    return {"f1": f1_score(y, pred, zero_division=0), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0)}


def stack(feats, groups):
    """Join the chosen feature groups side by side into one matrix.

    Args:
        feats: dict of feature matrices by group name.
        groups: names of the groups to use.

    Returns:
        The concatenated matrix, or None when `groups` is empty.
    """
    return np.hstack([feats[g] for g in groups]) if groups else None


def run_seed(seed):
    """Run the whole comparison for one seed on the fault streams.

    Steps: build two sets of fault streams (faults on the same hosts as training, and on other hosts);
    build the template vocabulary from the training slots; then for each window size train the
    keyword rule and the feature-set models (all groups, one group removed, one group alone),
    score them on later time and on the unseen hosts, and run a random-split leakage check.

    Args:
        seed: random seed for the data and the models.

    Returns:
        Dict of metrics by window size and configuration.
    """
    # Two sets of fault streams: faults on the same hosts as training, and faults on other hosts.
    train_hosts = make_streams(seed)                                    # faults concentrated on hosts 0-3
    shift_hosts = make_streams(seed + 1000, fault_hosts=tuple(range(20, 24)))   # faults on other hosts
    # vocabulary of masked templates from the training slots only
    # Message-type vocabulary from the training slots only.
    vocab = {}
    for hd in train_hosts:
        for t in hd["text"][:TRAIN_SLOTS * hd["slot_len"]]:
            vocab.setdefault(template(t), len(vocab))
    res = {}
    # One window size at a time: build features and evaluate.
    for W in WINDOWS:
        F, y, sp, hid, ei, ep, kws = build(train_hosts, vocab, W, TRAIN_SLOTS)
        Fs, ys, sps, hids, eis, eps_, kwss = build(shift_hosts, vocab, W, 0)
        tr, te = sp == 0, sp == 1
        r = {}
        # --- current approach: keyword rule on the window, threshold tuned on train ---
        # Keyword rule: best threshold on the training windows.
        thr = max(range(1, 12), key=lambda t: f1_score(y[tr], (kws[tr] >= t).astype(int), zero_division=0))
        kp = (kws >= thr).astype(int)
        r["keyword"] = {**clf_scores(y[te], kp[te]), **episode_metrics(train_hosts, kp, y, ep, hid, ei, te), "threshold": thr}
        ksp = (kwss >= thr).astype(int)
        r["keyword_shift"] = {**clf_scores(ys, ksp), **episode_metrics(shift_hosts, ksp, ys, eps_, hids, eis, np.ones(len(ys), bool))}
        # --- proposed: streaming feature sets + classifier, with group ablations ---
        # Feature-group ablations.
        configs = {"all": GROUPS, "-identity": [g for g in GROUPS if g != "identity"],
                   "-severity": [g for g in GROUPS if g != "severity"],
                   "-templates": [g for g in GROUPS if g != "templates"],
                   "-numeric": [g for g in GROUPS if g != "numeric"],
                   "severity_only": ["severity"], "identity_only": ["identity"]}
        for name, groups in configs.items():
            X, Xs = stack(F, groups), stack(Fs, groups)
            m = RandomForestClassifier(150, min_samples_leaf=3, n_jobs=-1, random_state=seed).fit(X[tr], y[tr])
            p = m.predict(X[te])
            ps = m.predict(Xs)
            r[name] = {**clf_scores(y[te], p), **episode_metrics(train_hosts, np.where(te, m.predict(X), 0), y, ep, hid, ei, te)}
            r[name + "_shift"] = {**clf_scores(ys, ps), **episode_metrics(shift_hosts, ps, ys, eps_, hids, eis, np.ones(len(ys), bool))}
        # --- leakage check: random split of overlapping windows instead of chronological ---
        rng = np.random.RandomState(seed)
        rnd = rng.rand(len(y)) < 0.6
        X = stack(F, GROUPS)
        m = RandomForestClassifier(150, min_samples_leaf=3, n_jobs=-1, random_state=seed).fit(X[rnd], y[rnd])
        r["all_random_split"] = clf_scores(y[~rnd], m.predict(X[~rnd]))
        res[W] = r
        print(f"seed {seed} W={W}: kw f1={r['keyword']['f1']:.3f}  all f1={r['all']['f1']:.3f}", flush=True)
    return res


def aggregate(allres):
    """Average every metric across seeds.

    Args:
        allres: dict mapping seed to the dict returned by run_seed.

    Returns:
        Dict by window size, configuration and metric, each holding the mean and standard
        deviation over seeds (None when a value is missing).
    """
    out = {}
    for W in WINDOWS:
        out[W] = {}
        for cfg in allres[SEEDS[0]][W]:
            out[W][cfg] = {}
            for k in allres[SEEDS[0]][W][cfg]:
                vals = [allres[s][W][cfg][k] for s in SEEDS]
                if any(v is None for v in vals):
                    out[W][cfg][k] = {"mean": None, "std": None}
                else:
                    out[W][cfg][k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    return out


def main():
    """Run every seed, average the results and write docs/streaming_results.json."""
    allres = {s: run_seed(s) for s in SEEDS}
    agg = aggregate(allres)
    path = os.path.join(ROOT, "docs", "streaming_results.json")
    with open(path, "w") as f:
        json.dump({"seeds": SEEDS, "windows": WINDOWS, "agg": agg}, f, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    sys.exit(main())
