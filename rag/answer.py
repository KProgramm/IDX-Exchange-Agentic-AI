"""
Week 8: grounded answer from retrieved chunks. One Gemini call per question, no retries.

Same client setup as parser/parse_query.py (google-genai, GEMINI_API_KEY from .env, GEMINI_MODEL).
Free tier is 5 requests/minute; a 429 raises RateLimited so the CLI can say so and still show the chunks.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402
from google import genai  # noqa: E402
from google.genai import errors, types  # noqa: E402

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

SYSTEM_PROMPT = """You answer questions about real estate concepts, MLS field definitions and market terminology.
Answer using ONLY the context below. Never use outside knowledge, even if you know the answer.
Each context passage starts with a label like [primer p.3] or [schema_reference]; cite the labels you used in square brackets.
If the context does not contain the answer, say exactly that ("The indexed documents don't contain this.") and name
the closest source you were given, without guessing an answer. Be concise."""


class RateLimited(RuntimeError):
    pass


def label(chunk):
    return f"[{chunk['source']} p.{chunk['page']}]" if chunk.get("page") else f"[{chunk['source']}]"


def build_prompt(question, chunks):
    context = "\n\n".join(f"{label(c)} {c['text']}" for c in chunks)
    return f"Answer using only the context below:\n\n{context}\n\nQuestion: {question}"


def rag_answer(question, chunks, client=None):
    """One LLM call. Raises RateLimited on HTTP 429; any other error propagates unchanged."""
    if client is None:
        load_dotenv(ROOT / ".env")
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    config = types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0)
    try:
        resp = client.models.generate_content(model=MODEL, contents=build_prompt(question, chunks), config=config)
    except errors.APIError as e:
        if getattr(e, "code", None) == 429:
            raise RateLimited("Gemini rate limit (HTTP 429): free tier is 5 requests/minute. Wait a minute and retry.") from e
        raise
    return (resp.text or "").strip()
