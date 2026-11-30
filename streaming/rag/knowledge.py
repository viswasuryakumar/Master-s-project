"""Knowledge base built ONLY from the training period (so retrieval never sees the answer for test windows).

Three sources of evidence for a window of log lines:
  1. message-type history   how often each message type was part of an alert (smoothed)
  2. similar past windows   cosine similarity of tf-idf weighted message-type counts; shows which kinds of
                            lines were the alerts in those windows
  3. runbook notes          optional: paragraphs of a markdown file ranked by tf-idf against the window text
"""
from pathlib import Path

import numpy as np

SMOOTH = 2.0


class KnowledgeBase:
    def __init__(self, templates, cnt, alr, X, C, A, idf, runbook=None, window=20):
        self.templates = list(templates)
        self.V = len(self.templates) + 1               # last id = padding / unseen
        self.cnt, self.alr, self.X, self.C, self.A, self.idf = cnt, alr, X, C, A, idf
        self.window = window
        self.global_rate = float(alr.sum() / max(cnt.sum(), 1.0))
        self.prior = (alr + SMOOTH * self.global_rate) / (cnt + SMOOTH)
        self.runbook = runbook

    # ---------- construction ----------
    @classmethod
    def build(cls, d, upto, n_index=60000, window=20, seed=0, runbook_path=None):
        """d: dict with 'tid' (type id per message), 'y' (1 = alert line), 'templates'."""
        V = len(d["templates"]) + 1
        tid, y = d["tid"][:upto], d["y"][:upto]
        cnt = np.bincount(tid, minlength=V).astype(float)
        alr = np.bincount(tid[y == 1], minlength=V).astype(float)
        rng = np.random.RandomState(seed)
        starts = np.arange(rng.randint(window), upto - window, window)
        starts = rng.choice(starts, min(n_index, len(starts)), replace=False)
        idx = starts[:, None] + np.arange(window)[None, :]
        n = len(starts)
        C = np.zeros((n, V), np.uint8)
        A = np.zeros((n, V), np.uint8)
        rows = np.repeat(np.arange(n), window)
        np.add.at(C, (rows, tid[idx].ravel()), 1)
        mask = (y[idx] == 1).ravel()
        np.add.at(A, (rows[mask], tid[idx].ravel()[mask]), 1)
        df = (C > 0).sum(0)
        idf = (np.log((n + 1) / (df + 1)) + 1).astype(np.float32)
        X = C.astype(np.float32) * idf
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
        return cls(d["templates"], cnt, alr, X, C, A, idf, _load_runbook(runbook_path), window)

    # ---------- lookups ----------
    def type_stats(self, tid):
        if tid >= self.V - 1:
            return {"seen": 0, "alerts": 0, "rate": None, "score": self.global_rate}
        return {"seen": int(self.cnt[tid]), "alerts": int(self.alr[tid]),
                "rate": float(self.alr[tid] / max(self.cnt[tid], 1)), "score": float(self.prior[tid])}

    def rank_lines(self, lines):
        """Lines ranked most-suspicious first by message-type history. Returns [(line_no, score), ...]."""
        scored = [(l.idx, self.type_stats(l.tid)["score"]) for l in lines]
        return sorted(scored, key=lambda t: (-t[1], t[0]))

    def similar_windows(self, lines, k=5):
        q = np.zeros(self.V, np.float32)
        for l in lines:
            if l.tid < self.V - 1:
                q[l.tid] += 1
        q *= self.idf
        norm = np.linalg.norm(q)
        if norm == 0:
            return []
        sims = self.X @ (q / norm)
        out = []
        for j in np.argsort(-sims)[:k]:
            alert_types = np.flatnonzero(self.A[j])
            alert_types = alert_types[np.argsort(-self.A[j][alert_types])][:2]
            out.append({"similarity": float(sims[j]), "n_alert_lines": int(self.A[j].sum()),
                        "alert_types": [(self.templates[t], int(self.A[j][t])) for t in alert_types]})
        return out

    def runbook_notes(self, lines, k=2, min_score=0.08):
        if not self.runbook:
            return []
        vec, mat, paras = self.runbook
        q = vec.transform([" ".join(l.text for l in lines)])
        sims = (mat @ q.T).toarray().ravel()
        return [paras[i] for i in np.argsort(-sims)[:k] if sims[i] >= min_score]

    # ---------- text shown to the LLM ----------
    def evidence_text(self, lines, k_windows=5):
        out, seen = ["Message-type history (training period only):"], set()
        for l in lines:
            if l.tid in seen:
                continue
            seen.add(l.tid)
            s = self.type_stats(l.tid)
            where = ",".join(f"L{m.idx}" for m in lines if m.tid == l.tid)
            if s["seen"] == 0:
                out.append(f"- {where}: never seen before")
            else:
                out.append(f"- {where}: seen {s['seen']:,} times, part of an alert {s['rate']:.0%} of the time")
        sims = self.similar_windows(lines, k_windows)
        if sims:
            out.append("\nSimilar past windows and the kinds of lines that were alerts in them:")
            for i, w in enumerate(sims, 1):
                if w["n_alert_lines"]:
                    kinds = "; ".join(f'"{t[:70]}" x{c}' for t, c in w["alert_types"])
                    out.append(f"{i}. similarity {w['similarity']:.2f}: {w['n_alert_lines']} alert line(s): {kinds}")
                else:
                    out.append(f"{i}. similarity {w['similarity']:.2f}: no alert lines")
        notes = self.runbook_notes(lines)
        if notes:
            out.append("\nRunbook notes:")
            out += [f"- {n[:400]}" for n in notes]
        return "\n".join(out)


def _load_runbook(path):
    if not path or not Path(path).exists():
        return None
    from sklearn.feature_extraction.text import TfidfVectorizer
    paras = [p.strip() for p in Path(path).read_text().split("\n\n") if len(p.strip()) > 30]
    if not paras:
        return None
    vec = TfidfVectorizer(stop_words="english")
    return vec, vec.fit_transform(paras), paras
