"""Shared data types and the BGL line parser."""
from dataclasses import dataclass


@dataclass
class Line:
    idx: int          # 1-based position inside the window (what the LLM cites as [L#])
    text: str         # the log message text
    tid: int          # message-type id from the online parser (>= number of known types means 'unseen')
    level: str = ""   # severity, e.g. INFO / FATAL
    ts: float = 0.0   # unix time


def parse_bgl_line(raw):
    """BGL: label epoch date node time node type component level message...  -> dict, or None if malformed."""
    p = raw.split(None, 9)
    if len(p) < 10:
        return None
    return {"label": p[0], "alert": p[0] != "-", "epoch": int(p[1]), "node": p[3], "level": p[8],
            "text": p[9].strip(), "ts": int(p[1]) + int(p[4][-6:]) / 1e6}
