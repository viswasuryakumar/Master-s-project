"""Which log line explains the failure? Localisation baselines on LogChunks (real CI build logs, CPU only).

  .venv/bin/python -m streaming.logchunks_eval        -> docs/logchunks_results.json (split by build id)
  .venv/bin/python -m streaming.logchunks_eval repo   -> docs/logchunks_results_by_repo.json (whole repositories held out)

Data: LogChunks (Brandt, Panichella, Beller 2020; Zenodo 3632351, CC-BY-4.0): 797 failed Travis CI build logs,
each with a manually labelled chunk of lines that explains why the build failed.
Ground truth here: log lines that align with the labelled chunk. The chunk is split at '...' elisions; each
segment is aligned to the log by finding the position where its lines appear consecutively (ANSI codes
and whitespace stripped). Logs where fewer than half of the chunk's lines can be aligned are dropped.
These are build logs, not infrastructure logs, so results do not transfer directly to BGL-style data.

Split: logs ordered by Travis build id (roughly time); the first 70% build the retrieval index, the last 30% test.
Scorers (higher = more likely explains the failure):
  random        random line
  last_line     the last non-empty line
  keyword       weighted error words (same list as bgl_demo.py)
  rarest        rarest message type in the training logs
  retrieval     smoothed share of training occurrences of this message type that were inside a labelled chunk
Metrics per test log: top-k hit (k=1,3,10: a chosen line is in the labelled chunk), MRR of the first labelled
line, and the median share of the log you must read (in ranked order) before reaching it.
"""
import glob
import json
import os
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np

from streaming.bgl_real import KEYWORDS
from streaming.drain import DrainLite

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "data", "logchunks", "LogChunks")
OUT = os.path.join(ROOT, "docs", "logchunks_results.json")
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\r")
SEEDS, TRAIN_FRAC, MIN_ALIGN, MAX_LINES = [42, 1, 2], 0.7, 0.5, 20000
METHODS = ["random", "last_line", "keyword", "rarest", "retrieval"]


def norm(s):
    """Normalise a log line so it can be compared with another.

    Removes ANSI colour codes and carriage returns, collapses runs of whitespace and trims the ends.

    Args:
        s: raw line.

    Returns:
        The cleaned line.
    """
    return re.sub(r"\s+", " ", ANSI.sub("", s)).strip()


def kw(text):
    """Score a line by the error words it contains.

    Args:
        text: line text.

    Returns:
        Sum of the weights of the KEYWORDS found in the lower-cased text (0 if none).
    """
    low = text.lower()
    return sum(w for k, w in KEYWORDS.items() if k in low)


def segments(chunk):
    """Split a labelled chunk into runs of lines separated by '...' elisions.

    Args:
        chunk: the hand-labelled chunk text.

    Returns:
        List of segments; each segment is a list of normalised, non-empty chunk lines.
    """
    seg, out = [], []
    for ln in chunk.splitlines():
        n = norm(ln)
        if n in ("...", "…"):
            if seg:
                out.append(seg)
            seg = []
        elif n:
            seg.append(n)
    if seg:
        out.append(seg)
    return out


def align(lines, segs):
    """Locate the labelled chunk inside the log.

    For each segment, finds the position in the log where the segment's lines appear in order (small
    gaps allowed) with the most matches, and collects those log line indexes.

    Args:
        lines: normalised log lines.
        segs: chunk segments from segments().

    Returns:
        (matched_line_indexes, matched_share): the set of aligned log lines and the share of chunk
        lines that were matched.
    """
    pos = {}
    for i, l in enumerate(lines):
        pos.setdefault(l, []).append(i)
    gt, total = set(), sum(len(s) for s in segs)
    for seg in segs:
        best = []
        for start in pos.get(seg[0], []):
            m, j = [start], start
            for s in seg[1:]:
                nxt = next((k for k in range(j + 1, min(j + 4, len(lines))) if lines[k] == s), None)
                if nxt is None:
                    continue
                m.append(nxt)
                j = nxt
            if len(m) > len(best):
                best = m
        gt.update(best)
    return gt, len(gt) / max(1, total)


def load():
    """Load the logs and their labelled chunks, align them, and keep the logs that align well.

    Reads each repository's XML file of labelled chunks, loads the matching log (skipping logs
    longer than MAX_LINES), aligns the chunk to the log lines, and keeps logs where at least
    MIN_ALIGN of the chunk's lines were found. Each item stores the lines, the labelled line
    indexes, the build id and the repository.

    Returns:
        List of items ordered by build id (roughly by time).
    """
    items = []
    for xml in sorted(glob.glob(os.path.join(BASE, "build-failure-reason", "*", "*.xml"))):
        try:
            root = ET.parse(xml).getroot()
        except ET.ParseError:
            continue
        for ex in root.findall("Example"):
            log, chunk = ex.findtext("Log"), ex.findtext("Chunk")
            p = os.path.join(BASE, "logs", log) if log else None
            if not p or not os.path.exists(p) or not chunk:
                continue
            raw = open(p, encoding="utf-8", errors="replace").read().split("\n")
            lines = [norm(x) for x in raw]
            if len(lines) > MAX_LINES:
                continue
            gt, frac = align(lines, segments(chunk))
            if gt and frac >= MIN_ALIGN:
                items.append({"log": log, "lines": lines, "gt": sorted(gt), "build": int(re.search(r"(\d+)\.log$", log).group(1)),
                              "align_frac": frac})
    for it in items:
        it["repo"] = it["log"].split("/")[1]
    items.sort(key=lambda x: x["build"])
    return items


def main():
    """Score responsible-line methods on real build logs and write docs/logchunks_results.json.

    Steps:
        1. Load and align the logs; split them by build time, or with the 'repo' argument by
           holding out whole repositories.
        2. Mine message types over all lines, and learn from the training logs how often each type
           fell inside a labelled chunk (the retrieval prior).
        3. For each test log, score every line with the random, last-line, keyword, rarest and
           retrieval methods and rank them.
        4. Report top-1, top-3 and top-10 hit rates, MRR and the median share of the log read
           before the first labelled line, averaged over seeds (seeds only change tie-breaking).
    """
    items = load()
    # Split by build time, or (with the 'repo' argument) hold out whole repositories.
    by_repo = len(sys.argv) > 1 and sys.argv[1] == "repo"
    if by_repo:      # hold out whole repositories: every test repo is unseen
        repos = sorted({i["repo"] for i in items})
        held = set(np.random.RandomState(0).choice(repos, int(len(repos) * (1 - TRAIN_FRAC)), replace=False))
        train, test = [i for i in items if i["repo"] not in held], [i for i in items if i["repo"] in held]
    else:
        split = int(len(items) * TRAIN_FRAC)
        train, test = items[:split], items[split:]
    # Mine message types over all lines so lines can be compared across logs.
    drain = DrainLite()
    tids = lambda it: np.array([drain.add(l) if l else drain.add("<blank>") for l in it["lines"]])
    for it in items:
        it["tid"] = tids(it)
    V = len(drain.templates) + 1
    # Retrieval prior from the training logs only: how often each message type fell inside a labelled chunk.
    cnt, alr = np.zeros(V), np.zeros(V)
    for it in train:
        np.add.at(cnt, it["tid"], 1)
        np.add.at(alr, it["tid"][it["gt"]], 1)
    g = alr.sum() / cnt.sum()
    prior = (alr + 2 * g) / (cnt + 2)
    rare = -np.log((cnt + 1) / (cnt.sum() + V))
    print(f"aligned logs: {len(items)} (train {len(train)}, test {len(test)}); median log length {int(np.median([len(i['lines']) for i in items]))} lines; "
          f"median labelled lines {int(np.median([len(i['gt']) for i in items]))}; mean alignment {np.mean([i['align_frac'] for i in items]):.2f}")
    res = {}
    # Seeds only change random tie-breaking.
    for seed in SEEDS:
        rng = np.random.RandomState(seed)
        agg = {m: {"top1": [], "top3": [], "top10": [], "mrr": [], "read_share": []} for m in METHODS}
        for it in test:
            n = len(it["lines"])
            nonblank = np.array([bool(l) for l in it["lines"]])
            is_gt = np.zeros(n, bool)
            is_gt[it["gt"]] = True
            noise = rng.rand(n) * 1e-6
            # Line scores for each method (higher = more likely to explain the failure).
            S = {"random": rng.rand(n), "last_line": np.arange(n, dtype=float),
                 "keyword": np.array([kw(l) for l in it["lines"]], float) + noise,
                 "rarest": rare[it["tid"]] + noise, "retrieval": prior[it["tid"]] + noise}
            for m in METHODS:
                s = np.where(nonblank, S[m], -1e9)
                order = np.argsort(-s)[: nonblank.sum()]
                hit = is_gt[order]
                first = int(hit.argmax()) if hit.any() else len(order)
                a = agg[m]
                a["top1"].append(hit[:1].any()); a["top3"].append(hit[:3].any()); a["top10"].append(hit[:10].any())
                a["mrr"].append(1.0 / (first + 1)); a["read_share"].append((first + 1) / len(order))
        res[str(seed)] = {m: {k: float(np.mean(v)) if k != "read_share" else float(np.median(v)) for k, v in agg[m].items()} for m in METHODS}
        res[str(seed)]["_n"] = {"train": len(train), "test": len(test)}
    # Save the results and print the mean over seeds.
    json.dump(res, open(OUT.replace(".json", "_by_repo.json") if by_repo else OUT, "w"), indent=1)
    print(f"\nsplit = {'held-out repositories' if by_repo else 'by build id (time)'}; mean over seeds, test logs n={len(test)}")
    print(f"{'method':12s} top1   top3   top10  mrr    median share of log read before first hit")
    for m in METHODS:
        f = lambda k: np.mean([res[s][m][k] for s in res])
        print(f"{m:12s} {f('top1'):.3f}  {f('top3'):.3f}  {f('top10'):.3f}  {f('mrr'):.3f}  {f('read_share'):.4f}")


if __name__ == "__main__":
    sys.exit(main())
