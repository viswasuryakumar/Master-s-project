"""Measure the RAG localiser on BGL hard windows against the answer key (BGL's alert tags).

  .venv/bin/python -m streaming.rag.evaluate --n 100

Three settings, same windows:
  retrieval_only      no LLM: message-type history ranking (the baseline an LLM has to beat)
  llm_no_retrieval    LLM sees the lines only
  llm_rag             LLM sees the lines plus retrieved evidence
Reported: share of windows where the first / any of the top-3 suspects is a labelled alert line,
how often the LLM answer was used (source = llm) versus the retrieval fallback, how many suspect lines the
grounding check rejected, and token usage. Answers are cached in data/rag_cache/, so a re-run is free.
Writes docs/rag_eval_results.json. Only the training period feeds retrieval; windows come from the later period.
"""
import argparse
import json
import sys
from pathlib import Path

from streaming.rag import bgl_source
from streaming.rag.config import ROOT, get_settings
from streaming.rag.knowledge import KnowledgeBase
from streaming.rag.llm import CachedClient, LLMClient
from streaming.rag.pipeline import RagLocalizer


def score(results, truths):
    n = len(results)
    top1 = top3 = 0
    src = {}
    rejected = produced = 0
    tok_in = tok_out = 0
    for r, truth in zip(results, truths):
        hits = [truth[s["line"] - 1] for s in r["suspects"]]
        top1 += bool(hits[:1] and hits[0])
        top3 += any(hits[:3])
        src[r["source"]] = src.get(r["source"], 0) + 1
        rejected += len(r["ungrounded"])
        produced += len(r["ungrounded"]) + (len(r["suspects"]) if r["source"] == "llm" else 0)
        tok_in += r["usage"].get("input_tokens", 0)
        tok_out += r["usage"].get("output_tokens", 0)
    return {"windows": n, "top1_hit": top1 / n, "top3_hit": top3 / n, "sources": src,
            "llm_suspects_rejected_by_grounding": rejected, "llm_suspects_produced": produced,
            "input_tokens": tok_in, "output_tokens": tok_out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runbook")
    a = ap.parse_args()

    s = get_settings()
    d, split = bgl_source.load_data()
    kb = KnowledgeBase.build(d, split, runbook_path=a.runbook)
    starts = bgl_source.pick_hard_windows(d, split, a.n, a.seed)
    windows = bgl_source.fetch_windows(d, starts)
    truths = [t for _, t in windows]
    print(f"{len(windows)} hard windows from the unseen period")

    client = CachedClient(LLMClient(s), s.cache_dir / "eval_cache.jsonl", s.model)
    settings = {"retrieval_only": RagLocalizer(kb, None),
                "llm_no_retrieval": RagLocalizer(kb, client, use_retrieval=False),
                "llm_rag": RagLocalizer(kb, client, use_retrieval=True)}
    out = {}
    for name, loc in settings.items():
        res = [loc.localize(lines) for lines, _ in windows]
        out[name] = score(res, truths)
        print(f"{name:18s} top1={out[name]['top1_hit']:.1%} top3={out[name]['top3_hit']:.1%} sources={out[name]['sources']} "
              f"rejected={out[name]['llm_suspects_rejected_by_grounding']}/{out[name]['llm_suspects_produced']}")
    out["_meta"] = {"model": s.model, "api_calls": client.calls, "cache_hits": client.hits, "seed": a.seed}
    path = Path(ROOT) / "docs" / "rag_eval_results.json"
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    sys.exit(main())
