"""Parse the LLM's JSON answer and check every claim against the actual window (the grounding check)."""
import json
import re


def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def parse_answer(text):
    """Extract the JSON object from the reply (tolerates code fences / extra words). Raises ValueError if unusable."""
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b <= a:
        raise ValueError("no JSON object in LLM reply")
    data = json.loads(text[a:b + 1])
    if not isinstance(data, dict):
        raise ValueError("LLM reply is not a JSON object")
    suspects = []
    for s in (data.get("suspect_lines") or [])[:5]:
        if not isinstance(s, dict):
            continue
        try:
            line = int(s.get("line"))
        except (TypeError, ValueError):
            line = None
        try:
            conf = min(1.0, max(0.0, float(s.get("confidence", 0.0))))
        except (TypeError, ValueError):
            conf = 0.0
        suspects.append({"line": line, "quote": str(s.get("quote", "")), "reason": str(s.get("reason", "")),
                         "confidence": conf})
    return {"uncertain": bool(data.get("uncertain", False)), "suspect_lines": suspects,
            "hypothesis": str(data.get("hypothesis", "")),
            "checks": [str(c) for c in (data.get("checks") or [])][:3]}


MIN_QUOTE_CHARS = 6


def ground(suspects, lines):
    """Mark each suspect grounded or not.
    grounded: the cited line exists and the quote is (a normalised) part of that line.
    relocated: the line number was wrong but the quote matches exactly one other line, so we correct it.
    Anything else is kept (for the audit trail) but marked ungrounded."""
    texts = {l.idx: norm(l.text) for l in lines}
    out, used = [], set()
    for s in suspects:
        s = dict(s)
        q = norm(s["quote"])
        s["grounded"], s["relocated"] = False, False
        if len(q) >= MIN_QUOTE_CHARS:
            if s["line"] in texts and q in texts[s["line"]]:
                s["grounded"] = True
            else:
                hits = [i for i, t in texts.items() if q in t]
                if len(hits) == 1:
                    s["line"], s["grounded"], s["relocated"] = hits[0], True, True
        if s["grounded"] and s["line"] in used:       # same line cited twice: keep the first
            s["grounded"] = False
        if s["grounded"]:
            used.add(s["line"])
        out.append(s)
    return out
