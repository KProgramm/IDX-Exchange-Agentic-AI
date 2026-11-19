"""
Week 8: document-aware RAG assistant (real estate terms, MLS field definitions, market summaries).

Usage:
    python rag/cli.py --build                       regenerate the two generated docs, then embed all four sources
    python rag/cli.py "What does DOM mean?"         retrieve top 4 chunks, then one Gemini call to answer
    python rag/cli.py "What is DOM?" --retrieve-only    no Gemini call; just the chunks, sources and scores
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag import index  # noqa: E402

PREVIEW_CHARS = 300


def show_chunks(chunks, full=False):
    for i, c in enumerate(chunks, 1):
        page = f" p.{c['page']}" if c.get("page") else ""
        text = c["text"] if full or len(c["text"]) <= PREVIEW_CHARS else c["text"][:PREVIEW_CHARS] + "..."
        print(f"{i}. [{c['source']}{page}] score {c['score']:.3f}\n   {text}")


def build():
    from rag import gen_docs

    gen_docs.generate()
    chunks = index.collect_chunks()
    meta = index.build_index(chunks)
    print(f"Indexed {meta['chunk_count']} chunks with {meta['model']} -> {index.OUT_DIR}")
    for source, n in meta["chunks_per_source"].items():
        print(f"  {source}: {n}")


def main():
    ap = argparse.ArgumentParser(description="RAG over the IDX primer, Trestle metadata, market summaries and schema.")
    ap.add_argument("question", nargs="?", help="question to answer from the indexed documents")
    ap.add_argument("--build", action="store_true", help="(re)build the index")
    ap.add_argument("--retrieve-only", action="store_true", help="show retrieved chunks only; no Gemini call")
    ap.add_argument("--top-k", type=int, default=index.TOP_K)
    args = ap.parse_args()

    if args.build:
        build()
        if not args.question:
            return
    if not args.question:
        ap.error("give a question, or use --build")

    try:
        chunks = index.retrieve(args.question, top_k=args.top_k)
    except FileNotFoundError as e:
        sys.exit(str(e))

    if args.retrieve_only:
        show_chunks(chunks, full=True)
        return

    from rag.answer import RateLimited, rag_answer

    try:
        answer = rag_answer(args.question, chunks)
    except RateLimited as e:
        print(f"ERROR: {e}\nNo answer was generated. Retrieved chunks:\n", file=sys.stderr)
        show_chunks(chunks)
        sys.exit(2)
    print(f"Q: {args.question}\n\nA: {answer}\n\nRetrieved chunks:")
    show_chunks(chunks)


if __name__ == "__main__":
    main()
