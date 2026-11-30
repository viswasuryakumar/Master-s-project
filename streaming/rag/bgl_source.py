"""Load BGL windows (with the answer key) for the CLI and the evaluation."""
import numpy as np

from streaming.bgl_real import CACHE, LOG, TRAIN_FRAC
from streaming.drain import DrainLite
from streaming.rag.schema import Line, parse_bgl_line

W = 20


def load_data():
    d = dict(np.load(CACHE))
    n = len(d["tid"])
    return d, int(n * TRAIN_FRAC)


def pick_hard_windows(d, split, n, seed=0, window=W, max_alert_share=0.25):
    """Test-period windows with at least one alert line and at most max_alert_share alert lines."""
    rng = np.random.RandomState(seed)
    starts = np.arange(split + rng.randint(window), len(d["tid"]) - window, window)
    starts = rng.choice(starts, min(40 * n, len(starts)), replace=False)
    y = d["y"][starts[:, None] + np.arange(window)[None, :]]
    ok = (y.sum(1) >= 1) & (y.mean(1) <= max_alert_share)
    return np.sort(starts[ok][:n])


def fetch_windows(d, starts, window=W):
    """One pass over BGL.log to get the message text; returns [(lines, alert_flags), ...] in the order of starts."""
    need = {int(s) + j for s in starts for j in range(window)}
    last = max(need)
    text, kept = {}, 0
    with open(LOG, encoding="latin-1") as f:
        for raw in f:
            rec = parse_bgl_line(raw)
            if rec is None:
                continue
            if kept in need:
                text[kept] = rec["text"]
            kept += 1
            if kept > last:
                break
    out = []
    for s in starts:
        s = int(s)
        lines = [Line(j + 1, text[s + j], int(d["tid"][s + j]), str(d["levels"][d["lvl"][s + j]]), float(d["ts"][s + j]))
                 for j in range(window)]
        out.append((lines, [bool(x) for x in d["y"][s:s + window]]))
    return out


def warm_parser(upto):
    """An online parser warmed on the training lines, so new lines get the same type ids as the knowledge base.
    Lines of a type never seen in training get ids beyond the knowledge base and count as 'unseen'."""
    drain, kept = DrainLite(), 0
    with open(LOG, encoding="latin-1") as f:
        for raw in f:
            rec = parse_bgl_line(raw)
            if rec is None:
                continue
            drain.add(rec["text"])
            kept += 1
            if kept >= upto:
                break
    return drain
