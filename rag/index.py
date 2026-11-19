"""
Week 8: build and query the RAG index. Local all-MiniLM-L6-v2 embeddings, no paid APIs.

Sources (all read from DOCS_DIR, outside the repo; nothing there is ever copied into it):
    primer             Real_Estate_Data_Analys_Primer.pdf      (600-char chunks, 100 overlap)
    trestle            Trestle Property MetaData.pdf           (600-char chunks, 100 overlap)
    market_summaries   market_summaries.md                     (one chunk per blank-line block)
    schema_reference   schema_reference.md                     (one chunk per blank-line block)

Output, in data/rag/ (gitignored via data/):
    vectors.npy   float32, one L2-normalised row per chunk
    chunks.json   parallel list of {source, page, text}
    meta.json     model, dimension, chunk counts per source, build timestamp
"""

import json
import os
import re
import sys
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from embeddings.build_index import MODEL_NAME  # noqa: E402  (reuse the Week 6 model name)
from rag.gen_docs import DOCS_DIR  # noqa: E402

OUT_DIR = ROOT / "data" / "rag"
CHUNK_SIZE, OVERLAP, TOP_K = 600, 100, 4

PDF_SOURCES = {
    "primer": "Real_Estate_Data_Analys_Primer.pdf",
    "trestle": "Trestle Property MetaData.pdf",
}
MD_SOURCES = {"market_summaries": "market_summaries.md", "schema_reference": "schema_reference.md"}
# Only these four files are ever opened. Nothing else in DOCS_DIR, and nothing like .env.

# Trestle's per-page browser print header/footer ("5/13/24, 11:12 AMProperty", "Page 3 of 36", the URL).
_PAGE_NOISE = re.compile(r"^(\d+/\d+/\d+, .*|Page \d+ of \d+.*|https://\S+)$")


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    """Fixed-size character windows that overlap, as in the handbook; trailing sliver is dropped if fully overlapped."""
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be larger than overlap")
    text = re.sub(r"\s+", " ", text).strip()
    chunks, step = [], chunk_size - overlap
    for start in range(0, len(text), step):
        chunks.append(text[start:start + chunk_size])
        if start + chunk_size >= len(text):
            break
    return chunks


def read_pdf_pages(path):
    """[(page_number, text)] with the browser print header/footer removed."""
    import logging
    from pypdf import PdfReader

    logging.getLogger("pypdf").setLevel(logging.ERROR)  # silences 'wrong pointing object' noise
    pages = []
    for n, page in enumerate(PdfReader(str(path)).pages, 1):
        lines = [l for l in (page.extract_text() or "").splitlines() if not _PAGE_NOISE.match(l.strip())]
        pages.append((n, "\n".join(lines)))
    return pages


def pdf_chunks(source, path):
    """Chunk each page on its own so a chunk always has one page number."""
    out = []
    for n, text in read_pdf_pages(path):
        for c in chunk_text(text):
            out.append({"source": source, "page": n, "text": c})
    return out


def md_chunks(source, path):
    """One chunk per blank-line block (the generators write each block to stand alone); '#' headings are skipped."""
    out = []
    for block in re.split(r"\n\s*\n", Path(path).read_text()):
        block = re.sub(r"\s+", " ", block).strip()
        if not block or block.startswith("#"):
            continue
        out.append({"source": source, "page": None, "text": block})
    return out


def collect_chunks(docs_dir=DOCS_DIR):
    chunks = []
    for source, name in PDF_SOURCES.items():
        chunks += pdf_chunks(source, Path(docs_dir) / name)
    for source, name in MD_SOURCES.items():
        chunks += md_chunks(source, Path(docs_dir) / name)
    return chunks


@lru_cache(maxsize=1)
def _model(name):
    from sentence_transformers import SentenceTransformer  # slow import, so only when needed

    return SentenceTransformer(name)


def _write_atomic(path, write_fn):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        write_fn(f)
    os.replace(tmp, path)


def build_index(chunks, out_dir=OUT_DIR):
    """Embed every chunk and write the index. Returns the meta dict."""
    model = _model(MODEL_NAME)
    vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True, batch_size=64).astype(np.float32)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for c in chunks:
        counts[c["source"]] = counts.get(c["source"], 0) + 1
    meta = {
        "model": MODEL_NAME,
        "dimension": int(vectors.shape[1]),
        "chunk_count": len(chunks),
        "chunks_per_source": counts,
        "chunk_size": CHUNK_SIZE,
        "overlap": OVERLAP,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _write_atomic(out_dir / "vectors.npy", lambda f: np.save(f, vectors))
    _write_atomic(out_dir / "chunks.json", lambda f: f.write(json.dumps(chunks).encode()))
    _write_atomic(out_dir / "meta.json", lambda f: f.write(json.dumps(meta, indent=2).encode()))
    return meta


@lru_cache(maxsize=1)
def load_index(out_dir=OUT_DIR):
    try:
        meta = json.loads((out_dir / "meta.json").read_text())
        chunks = json.loads((out_dir / "chunks.json").read_text())
        vectors = np.load(out_dir / "vectors.npy")
    except FileNotFoundError as e:
        raise FileNotFoundError(f"{e.filename} not found. Run: python rag/cli.py --build") from e
    if meta["model"] != MODEL_NAME:
        raise ValueError(f"Index built with '{meta['model']}' but code uses '{MODEL_NAME}'; rebuild with --build.")
    if len(chunks) != len(vectors):
        raise ValueError(f"Index files disagree ({len(chunks)} chunks, {len(vectors)} vectors); rebuild with --build.")
    return vectors, chunks, meta


def retrieve(query, top_k=TOP_K, index=None):
    """Top chunks by cosine similarity: [{source, page, text, score}], best first."""
    query = (query or "").strip()
    if not query:
        raise ValueError("Question is empty.")
    vectors, chunks, meta = index or load_index()
    qvec = _model(meta["model"]).encode(query, normalize_embeddings=True).astype(np.float32)
    scores = vectors @ qvec  # vectors are normalised, so a dot product is the cosine
    k = min(max(1, int(top_k)), len(scores))
    top = np.argpartition(-scores, k - 1)[:k]
    top = top[np.argsort(-scores[top])]
    return [{**chunks[i], "score": float(scores[i])} for i in top]
