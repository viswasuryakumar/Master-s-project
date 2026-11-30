"""Interactive localiser.

  .venv/bin/python -m streaming.rag.app                       # first hard BGL window from the unseen period
  .venv/bin/python -m streaming.rag.app --index 5             # the 6th such window
  .venv/bin/python -m streaming.rag.app --no-llm              # retrieval only (no API key needed)
  .venv/bin/python -m streaming.rag.app --no-retrieval        # LLM without evidence (ablation)
  .venv/bin/python -m streaming.rag.app --text-file win.txt   # your own window, one message per line
  .venv/bin/python -m streaming.rag.app --runbook docs/runbook.md   # add runbook notes to the evidence
"""
import argparse
import sys

from streaming.rag import bgl_source
from streaming.rag.config import get_settings
from streaming.rag.knowledge import KnowledgeBase
from streaming.rag.llm import CachedClient, LLMClient, LLMError
from streaming.rag.pipeline import RagLocalizer
from streaming.rag.schema import Line


def make_llm(no_llm):
    if no_llm:
        return None
    s = get_settings()
    try:
        client = LLMClient(s)
    except LLMError as e:
        print(f"[no LLM] {e}\n[no LLM] continuing with retrieval only.\n")
        return None
    return CachedClient(client, s.cache_dir / "app_cache.jsonl", s.model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--no-retrieval", action="store_true")
    ap.add_argument("--text-file")
    ap.add_argument("--runbook")
    a = ap.parse_args()

    d, split = bgl_source.load_data()
    print("Building the knowledge base from the training period...")
    kb = KnowledgeBase.build(d, split, runbook_path=a.runbook)
    truth = None
    if a.text_file:
        drain = bgl_source.warm_parser(split)
        texts = [t.strip() for t in open(a.text_file, encoding="utf-8", errors="replace") if t.strip()]
        lines = [Line(i + 1, t, drain.add(t)) for i, t in enumerate(texts)]
    else:
        starts = bgl_source.pick_hard_windows(d, split, a.index + 1)
        lines, truth = bgl_source.fetch_windows(d, starts[a.index:a.index + 1])[0]

    loc = RagLocalizer(kb, make_llm(a.no_llm), use_retrieval=not a.no_retrieval)
    print("\nWINDOW")
    for l in lines:
        mark = "  <- labelled alert" if truth and truth[l.idx - 1] else ""
        print(f"  [L{l.idx:02d}] ({l.level or '?':7s}) {l.text[:100]}{mark}")
    if not a.no_retrieval:
        print("\nEVIDENCE SENT TO THE LLM\n" + kb.evidence_text(lines))
    r = loc.localize(lines)
    print(f"\nRESULT (source: {r['source']})")
    if r["error"]:
        print(f"  note: {r['error']}")
    for s in r["suspects"]:
        ok = "" if not truth else ("  [labelled alert]" if truth[s["line"] - 1] else "  [not labelled]")
        print(f"  L{s['line']:02d} conf {s['confidence']:.2f}{ok}  {s['quote'][:80]}\n        why: {s['reason']}")
    for s in r["ungrounded"]:
        print(f"  rejected (not found in the window): L{s['line']} \"{s['quote'][:60]}\"")
    if r["hypothesis"]:
        print(f"\nHypothesis: {r['hypothesis']}")
        print("Checks: " + "; ".join(r["checks"]))
    if r["uncertain"]:
        print("The model reports it is uncertain.")


if __name__ == "__main__":
    sys.exit(main())
