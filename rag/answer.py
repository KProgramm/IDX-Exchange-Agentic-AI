"""
Week 8: grounded answer from retrieved chunks. One Gemini call per question, no retries.

Same client setup as parser/parse_query.py (google-genai, GEMINI_API_KEY from .env, GEMINI_MODEL).
Free tier is 5 requests/minute; a 429 raises RateLimited so the CLI can say so and still show the chunks.
"""

import os
import re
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
the closest source you were given, without guessing an answer. Be concise.
Write plain text only, because the answer is read in a chat app that does not render formatting. No LaTeX or math
markup of any kind (no $...$, no \\text, \\frac, \\times), and no markdown (no **bold**, headings, backticks or tables).
Write a formula in words or with plain symbols, for example: ClosePrice divided by ListPrice, or ClosePrice / ListPrice.
Keep the [source] citations exactly as they appear, but do not add a "Sources:" list or line at the end: the app adds one. A dollar sign for money, such as $500,000, is fine."""


class RateLimited(RuntimeError):
    pass


# ---- plain-text clean-up -------------------------------------------------------------------------------------
# The prompt asks for plain text; this strips whatever slips through. Order matters: math first (it can contain
# the characters markdown uses), then markdown.

_MATH = [  # a $...$ span is math only if it contains a backslash, so "$500 and $600" (money) is left alone
    re.compile(r"\$\$(.+?)\$\$", re.S),
    re.compile(r"\$([^$\n]*\\[^$\n]*)\$"),
    re.compile(r"\\\((.+?)\\\)", re.S),
    re.compile(r"\\\[(.+?)\\\]", re.S),
]
_LATEX_SYMBOLS = [  # (regex, replacement); the lookahead keeps \\to from eating \\top, \\le from \\left
    (r"\\times(?![A-Za-z])", "x"), (r"\\cdot(?![A-Za-z])", "x"), (r"\\div(?![A-Za-z])", "/"),
    (r"\\approx(?![A-Za-z])", "~"), (r"\\leq?(?![A-Za-z])", "<="), (r"\\geq?(?![A-Za-z])", ">="),
    (r"\\neq(?![A-Za-z])", "!="), (r"\\(?:rightarrow|to)(?![A-Za-z])", "->"),
    (r"\\%", "%"), (r"\\\$", "$"), (r"\\[,;! ]", " "),
]


def _unlatex(expr):
    """LaTeX fragment -> plain text: \\text{X} becomes X, \\frac{a}{b} becomes (a) / (b), symbols become ASCII."""
    for _ in range(5):  # nested wrappers: \\text{\\textbf{x}}
        before = expr
        expr = re.sub(r"\\(?:text|textbf|textit|mathrm|mathbf|mathit|operatorname|mbox)\s*\{([^{}]*)\}", r"\1", expr)
        expr = re.sub(r"\\d?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"(\1) / (\2)", expr)
        if expr == before:
            break
    for pattern, plain in _LATEX_SYMBOLS:
        expr = re.sub(pattern, lambda m, plain=plain: plain, expr)
    expr = re.sub(r"\\[a-zA-Z]+", "", expr)  # any command not listed: drop the command, keep what's around it
    return re.sub(r"[{}]", "", expr).strip()


def to_plain_text(text):
    """Strip LaTeX/math markup and markdown formatting from a model answer. Citations and money are kept."""
    text = text.replace("\\$", "\x00")  # an escaped dollar is money, not a math delimiter; restored at the end
    for pattern in _MATH:
        text = pattern.sub(lambda m: _unlatex(m.group(1)), text)
    if "\\" in text:  # bare LaTeX outside any delimiters, e.g. "\text{ClosePrice} / \text{ListPrice}"
        text = _unlatex(text)
    text = re.sub(r"```[a-zA-Z]*\n?|```", "", text)                      # code fences
    text = re.sub(r"`([^`\n]*)`", r"\1", text)                           # inline code
    text = re.sub(r"(?m)^\s{0,3}#{1,6}\s+", "", text)                    # headings
    text = re.sub(r"\*\*(.+?)\*\*|__(.+?)__", lambda m: m.group(1) or m.group(2), text)  # bold
    text = re.sub(r"(?<![\w*])\*(?!\s)([^*\n]+?)(?<!\s)\*(?![\w*])", r"\1", text)    # italic *x*
    text = re.sub(r"(?m)^(\s*)[*+]\s+", r"\1- ", text)                   # bullets -> "- "
    text = re.sub(r"(?m)^\s*\|?[\s:|-]{3,}\|?\s*$", "", text)            # table separator rows
    text = re.sub(r"[ \t]{2,}", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).replace("\x00", "$").strip()


_SOURCES_LINE = re.compile(r"^\s*(?:[-*]\s*)?(?:\*\*)?(?:sources?|references?)(?:\*\*)?\s*:", re.I)


def strip_sources_line(text):
    """
    Drop a "Sources: ..." line the model wrote at the end (and any list items under it). The caller adds its own
    sources line, so keeping both shows two. Inline [source p.N] citations in the sentences are not touched.
    """
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if _SOURCES_LINE.match(line):
            rest = lines[i + 1:]
            if all(not r.strip() or re.match(r"^\s*(?:[-*\u2022]|\d+[.)])\s|^\s*\[", r) for r in rest):  # only a list may follow
                return "\n".join(lines[:i]).rstrip()
    return text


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
    return strip_sources_line(to_plain_text(resp.text or ""))
