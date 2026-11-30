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
        """Create an empty message-type (template) miner.

        Args:
            sim_threshold: minimum share of matching words (0 to 1) for a new message to join an
                existing template.
            max_children: stored but not used by the current matching.

        Sets up three structures: `groups` (candidate templates, keyed by word count and first word),
        `templates` (the list of templates, each a list of words) and `cache` (raw message text to
        template id, so repeated messages are instant).
        """
        self.sim = sim_threshold
        self.max_children = max_children
        self.groups = {}          # (n_tokens, first_token) -> list of cluster ids
        self.templates = []       # cluster id -> list of tokens
        self.cache = {}           # raw content -> cluster id

    @staticmethod
    def _tokens(content):
        """Split a message into words, masking the variable parts.

        Any word containing a digit, or written as a hex number such as 0x1f, becomes the wildcard
        '<*>', so messages that differ only in numbers or addresses look identical.

        Args:
            content: raw message text.

        Returns:
            List of words with wildcards in place of variable words.
        """
        return [WILD if (_HASDIGIT.search(t) or _HEXISH.match(t)) else t for t in content.split()]

    def _match(self, ids, toks):
        """Find the existing template that best fits a message.

        For every candidate template, compute the share of word positions where the template and the
        message agree or the template already has a wildcard, and keep the best one.

        Args:
            ids: ids of the candidate templates.
            toks: the message's masked words.

        Returns:
            The best template id, or None if even the best share is below the similarity threshold.
        """
        best, best_sim = None, -1.0
        for cid in ids:
            tpl = self.templates[cid]
            same = sum(1 for a, b in zip(tpl, toks) if a == b or a == WILD)
            s = same / len(toks)
            if s > best_sim:
                best, best_sim = cid, s
        return best if best_sim >= self.sim else None

    def add(self, content):
        """Assign a message to a message type, learning new types online.

        A message seen before returns instantly from the cache. Otherwise its variable words are
        masked and the miner looks, among templates with the same word count and first word, for a
        similar one. If found, the message joins it (any differing words in the template become
        wildcards); if not, a new template is created.

        Args:
            content: raw message text.

        Returns:
            Integer id of the message's template.
        """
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
        """Return the text of a template, with '<*>' where messages differed.

        Args:
            cid: template id.

        Returns:
            The template as one string.
        """
        return " ".join(self.templates[cid])
