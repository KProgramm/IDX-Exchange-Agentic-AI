"""
Tests for the Week 8 RAG pipeline (rag/index.py, answer.py, gen_docs.py, cli.py). No Gemini or database
calls: the LLM client, the DB and the embedding model are mocked. The last block runs the three handbook
questions against the real index in data/rag/ (local model only) and is skipped if it hasn't been built.

Usage:
    python tests/test_rag.py
"""

import contextlib
import io
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from google.genai import errors  # noqa: E402

from rag import answer, cli, gen_docs, index  # noqa: E402

failures = []


def check(name, condition):
    print(("PASS" if condition else "FAIL"), name)
    if not condition:
        failures.append(name)


# --- chunking ---
text = "word " * 400  # 2000 chars
chunks = index.chunk_text(text, 600, 100)
check("chunks are at most 600 chars", all(len(c) <= 600 for c in chunks))
check("consecutive chunks overlap by 100 chars", chunks[0][-100:] == chunks[1][:100])
check("short text is one chunk", index.chunk_text("hello   world") == ["hello world"])
check("empty text gives no chunks", index.chunk_text("   ") == [])
try:
    index.chunk_text("x", 100, 100)
    check("overlap >= size is rejected", False)
except ValueError:
    check("overlap >= size is rejected", True)

# --- PDF header/footer noise and markdown blocks ---
noise = index._PAGE_NOISE
check("print header removed", bool(noise.match("5/13/24, 11:12 AMProperty")))
check("page footer glued to URL removed", bool(noise.match("Page 36 of 36https://api-trestle.corelogic.com/x")))
check("real content kept", not noise.match("ListingKey is the primary key."))

with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "x.md"
    p.write_text("# Title\n\nFirst block\nwraps here.\n\nSecond block.\n")
    blocks = index.md_chunks("schema_reference", p)
    check("markdown: one chunk per block, headings skipped", [b["text"] for b in blocks] == ["First block wraps here.", "Second block."])

# --- retrieval with a fake model: the vectors are unit axes, so the answer is known ---
fake_chunks = [{"source": "primer", "page": 1, "text": "a"}, {"source": "trestle", "page": 2, "text": "b"},
               {"source": "schema_reference", "page": None, "text": "c"}]
vectors = np.eye(3, dtype=np.float32)
fake_model = mock.Mock()
fake_model.encode.return_value = np.array([0.1, 0.0, 0.9], dtype=np.float32)
with mock.patch.object(index, "_model", return_value=fake_model):
    hits = index.retrieve("q", top_k=2, index=(vectors, fake_chunks, {"model": index.MODEL_NAME}))
check("retrieve returns best first", [h["text"] for h in hits] == ["c", "a"])
check("retrieve attaches source and score", hits[0]["source"] == "schema_reference" and abs(hits[0]["score"] - 0.9) < 1e-6)
try:
    index.retrieve("   ", index=(vectors, fake_chunks, {"model": index.MODEL_NAME}))
    check("empty question is rejected", False)
except ValueError:
    check("empty question is rejected", True)

# --- generated docs: one chunk per table, listing every column ---
sold_cols = [{"Field": f"Col{i}", "Type": "double"} for i in range(46)]
rets_cols = [{"Field": f"Rcol{i}", "Type": "int"} for i in range(126)]
with mock.patch.object(gen_docs, "_columns", side_effect=lambda t: sold_cols if t == "california_sold" else rets_cols), \
        mock.patch.object(gen_docs, "_data_window", return_value=("2026-03-17", "2026-09-17", 6.0, "2026-03-18")):
    schema = gen_docs.build_schema_reference()
blocks = [b for b in schema.split("\n\n") if b.startswith("Columns in the")]
check("one columns chunk per table", len(blocks) == 2)
check("every california_sold column is in its chunk", all(f"Col{i}" in blocks[0] for i in range(46)))
check("every rets_property column is in its chunk", all(f"Rcol{i}" in blocks[1] for i in range(126)))
check("schema states real sale-date window", "2026-03-18 to 2026-09-17" in schema)
check("legacy mapping present", "L_Keyword2 is BedroomsTotal" in schema and "L_Keyword2 = bedrooms" in schema)

# --- answer: prompt wording, 429 handling, no retry ---
prompt = answer.build_prompt("What is DOM?", [{"source": "primer", "page": 6, "text": "Days on Market"}])
check("prompt uses the handbook wording and labels sources",
      prompt.startswith("Answer using only the context below:") and "[primer p.6] Days on Market" in prompt and prompt.endswith("Question: What is DOM?"))

client = mock.Mock()
client.models.generate_content.side_effect = errors.ClientError(429, {"error": {"message": "quota", "status": "RESOURCE_EXHAUSTED"}})
try:
    answer.rag_answer("q", fake_chunks, client=client)
    check("429 raises RateLimited", False)
except answer.RateLimited:
    check("429 raises RateLimited", True)
check("429 is not retried (one call)", client.models.generate_content.call_count == 1)

ok_client = mock.Mock()
ok_client.models.generate_content.return_value = mock.Mock(text=" Days on Market [primer p.6] ")
check("answer is returned stripped", answer.rag_answer("q", fake_chunks, client=ok_client) == "Days on Market [primer p.6]")

# --- CLI: on 429 it exits non-zero and still prints the chunks ---
scored = [{**c, "score": 0.5} for c in fake_chunks]
out, err = io.StringIO(), io.StringIO()
with mock.patch.object(index, "retrieve", return_value=scored), \
        mock.patch.object(answer, "rag_answer", side_effect=answer.RateLimited("rate limit 429")), \
        mock.patch.object(sys, "argv", ["rag", "What is DOM?"]), \
        contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
    try:
        cli.main()
        code = 0
    except SystemExit as e:
        code = e.code
check("CLI exits 2 on 429", code == 2)
check("CLI says why on 429", "rate limit 429" in err.getvalue())
check("CLI still shows chunks with source and score on 429", "[primer p.1] score 0.500" in out.getvalue())

out = io.StringIO()
with mock.patch.object(index, "retrieve", return_value=scored), \
        mock.patch.object(answer, "rag_answer", side_effect=AssertionError("LLM must not be called")), \
        mock.patch.object(sys, "argv", ["rag", "What is DOM?", "--retrieve-only"]), contextlib.redirect_stdout(out):
    cli.main()
check("--retrieve-only makes no LLM call and shows scores", "[schema_reference] score 0.500" in out.getvalue())

# --- real index (local model, no network): the handbook questions retrieve the right source ---
if (index.OUT_DIR / "meta.json").exists():
    def top_sources(q, k=4):
        return [h["source"] for h in index.retrieve(q, top_k=k)]

    check("real index: 'What does DOM mean?' hits the primer", top_sources("What does DOM mean?")[0] == "primer")
    hits = index.retrieve("What columns are in california_sold?", top_k=4)
    check("real index: columns question hits the full california_sold column chunk",
          any(h["text"].startswith("Columns in the california_sold table") and "LotSizeSquareFeet" in h["text"] for h in hits))
    check("real index: list-to-close question hits the primer", "primer" in top_sources("What is a list-to-close ratio?"))
else:
    print("SKIP real-index checks (run: python rag/cli.py --build)")

print(f"\n{len(failures)} failure(s)" if failures else "\nAll passed")
sys.exit(1 if failures else 0)
