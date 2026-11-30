"""The RAG localiser: retrieve -> ask the LLM -> ground the answer -> fall back to retrieval if needed."""
from streaming.rag.grounding import ground, parse_answer
from streaming.rag.llm import LLMError
from streaming.rag.prompt import SYSTEM, build_user


class RagLocalizer:
    """
    kb            KnowledgeBase (or any object with rank_lines(lines) and evidence_text(lines))
    llm           object with complete(system, user) -> (text, usage); None = retrieval only
    use_retrieval False = ablation: the LLM sees the lines but no history / similar windows
    top_n         how many suspect lines to return
    """

    def __init__(self, kb, llm=None, use_retrieval=True, top_n=3):
        self.kb, self.llm, self.use_retrieval, self.top_n = kb, llm, use_retrieval, top_n

    def localize(self, lines):
        ranking = self.kb.rank_lines(lines)
        retrieval = [{"line": i, "score": round(s, 4)} for i, s in ranking[: self.top_n]]
        result = {"retrieval_ranking": retrieval, "suspects": [], "ungrounded": [], "usage": {},
                  "uncertain": False, "hypothesis": "", "checks": [], "source": "retrieval_only", "error": None}
        if self.llm is None:
            result["suspects"] = self._from_retrieval(lines, ranking)
            return result
        evidence = self.kb.evidence_text(lines) if self.use_retrieval else ""
        try:
            text, usage = self.llm.complete(SYSTEM, build_user(lines, evidence))
            result["usage"] = usage
            answer = parse_answer(text)
        except (LLMError, ValueError) as e:                   # LLM down, empty, or not valid JSON
            return self._fallback(result, lines, ranking, f"{type(e).__name__}: {e}")
        checked = ground(answer["suspect_lines"], lines)
        good = sorted([s for s in checked if s["grounded"]], key=lambda s: -s["confidence"])[: self.top_n]
        result.update(uncertain=answer["uncertain"], hypothesis=answer["hypothesis"], checks=answer["checks"],
                      ungrounded=[s for s in checked if not s["grounded"]])
        if not good:
            return self._fallback(result, lines, ranking, "no grounded suspect in the LLM answer")
        result.update(suspects=good, source="llm")
        return result

    def _from_retrieval(self, lines, ranking):
        by_idx = {l.idx: l for l in lines}
        return [{"line": i, "quote": by_idx[i].text, "reason": f"message type history score {s:.2f}",
                 "confidence": round(s, 4), "grounded": True, "relocated": False} for i, s in ranking[: self.top_n]]

    def _fallback(self, result, lines, ranking, reason):
        result.update(suspects=self._from_retrieval(lines, ranking), source="retrieval_fallback", error=reason)
        return result
