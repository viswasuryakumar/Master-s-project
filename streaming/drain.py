"""Drain-style online log template miner (simplified, dependency-free).

Online: each message is assigned to a template as it arrives, and templates generalise
(differing tokens become <*>) without any offline pass. Tokens containing digits are masked
up front, which is what makes the first-token / length index usable.
"""
import re

WILD = "<*>"
_HASDIGIT = re.compile(r"\d")
_HEXISH = re.compile(r"^0x[0-9a-fA-F]+$")


class DrainLite:
    def __init__(self, sim_threshold=0.5, max_children=100):
        self.sim = sim_threshold
        self.max_children = max_children
        self.groups = {}          # (n_tokens, first_token) -> list of cluster ids
        self.templates = []       # cluster id -> list of tokens
        self.cache = {}           # raw content -> cluster id

    @staticmethod
    def _tokens(content):
        return [WILD if (_HASDIGIT.search(t) or _HEXISH.match(t)) else t for t in content.split()]

    def _match(self, ids, toks):
        best, best_sim = None, -1.0
        for cid in ids:
            tpl = self.templates[cid]
            same = sum(1 for a, b in zip(tpl, toks) if a == b or a == WILD)
            s = same / len(toks)
            if s > best_sim:
                best, best_sim = cid, s
        return best if best_sim >= self.sim else None

    def add(self, content):
        """Return the template id for this message, creating/updating templates online."""
        cid = self.cache.get(content)
        if cid is not None:
            return cid
        toks = self._tokens(content) or [WILD]
        key = (len(toks), toks[0] if toks[0] != WILD else WILD)
        ids = self.groups.setdefault(key, [])
        cid = self._match(ids, toks)
        if cid is None:
            cid = len(self.templates)
            self.templates.append(toks)
            ids.append(cid)
        else:
            tpl = self.templates[cid]
            for i, (a, b) in enumerate(zip(tpl, toks)):
                if a != b:
                    tpl[i] = WILD
        self.cache[content] = cid
        return cid

    def template_text(self, cid):
        return " ".join(self.templates[cid])
