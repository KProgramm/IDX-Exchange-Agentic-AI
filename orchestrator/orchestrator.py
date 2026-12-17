"""
Week 9: multi-agent orchestrator. One entry point, orchestrate(message, user_id), that routes a message
to the five agents and merges what they return.

    propertySearch  search/search_listings.py   active listings (parser -> filters -> SQL)
    marketStats     market/stats.py             city summary, price trend, inventory
    recommendation  recommend/recommend.py      listings similar to one from the session's last results
    rag             rag/index.py + answer.py    real estate terms, MLS fields, handbook questions
    emailDraft      (stub)                      builds a draft only. It never sends anything. Real one: Week 11.

Routing: regex rules first, which cost nothing. Gemini is called only when no rule matches at all (the
free tier allows 5 calls/minute). A message that matches several intents is "mixed": its agents run in
parallel threads and their text is merged. emailDraft is the exception: it runs after the others because
its draft quotes what they found.

Gemini budget per message: at most 1 to classify, 1 to parse search filters (shared by search and market),
1 for the RAG answer.

Usage:
    python orchestrator/orchestrator.py "Find me affordable homes in Pasadena and tell me whether prices are rising" --user test
"""

import argparse
import json
import logging
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # first, so `orchestrator` is the package even when run as a script
sys.path.insert(1, str(ROOT / "parser"))

from chat.converse import NEXT_COMMANDS, PAGE_SIZE, RESET_COMMANDS, normalize  # noqa: E402
from session.session_store import FILTER_FIELDS, clear_session, get_session, merge_filters, update_session  # noqa: E402

# google-genai logs a harmless "Direct use of automatic function calling" warning on every call.
logging.getLogger("google_genai.models").setLevel(logging.ERROR)

AGENTS_ORDER = ["search", "market", "recommend", "knowledge", "email"]  # also the order sections are merged in
AGENT_NAMES = {
    "search": "propertySearch", "market": "marketStats", "recommend": "recommendation",
    "knowledge": "rag", "email": "emailDraft",
}
MIN_PRICE = 10_000  # list prices below this are placeholders in rets_property


# ---------------------------------------------------------------- routing

_WORDS = r"(?:dom|cdom|mls|hoa|apn|escrow|reso|rets|idx|trestle|list[- ]to[- ]close|sale[- ]to[- ]list|days on market|months? of supply)"
RULES = {
    "email": r"\b(e-?mail|draft)\b",
    "recommend": r"\b(similar|recommend\w*|more like|alternatives?|comparable|like (?:this|that|#?\d+|the (?:first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th)(?: one)?))\b",
    "knowledge": (
        r"\bwhat(?:'s| is| are| does| do)\b.{0,50}\b(?:mean|means|stand for)\b|\bdefin(?:e|ition)\b|\bmeaning of\b"
        r"|\bexplain\b|\bdifference between\b|\bwhat(?:'s| is| are) (?:an? |the )?" + _WORDS + r"\b|\bwhat is an? \w+"
    ),
    "market": (
        r"\b(?:market|trends?|trending|rising|falling|appreciat\w*|depreciat\w*|median|average|avg|inventory"
        r"|months? of supply|price per (?:sq|square)|days on market|prices? (?:are |is |have |has )?(?:up|down|going|increas\w*|decreas\w*|drop\w*)"
        r"|sold prices?|sale prices?)\b"
    ),
    "search": (
        r"\b(?:find|search|looking for|look for|get me|i (?:want|need))\b|\blistings? (?:in|for|near|under|with)\b|\bshow me (?:\w+ ){0,3}(?:homes?|houses?|condos?|townhomes?|properties|listings?)\b|\b\d+\+?\s*(?:bed|bd|br)\w*"
        r"|\b(?:under|below|less than|up to)\s*\$?\d"
    ),
}
DEFINITIONAL = re.compile(r"\bmean|\bdefin|\bstand for|\bexplain\b|\bdifference between\b", re.I)
# Market words that are also glossary terms ("days on market", "median"...) don't prove the user wants statistics.
STRONG_MARKET = re.compile(r"\b(?:(?<!on )market\b(?! mean)|trends?|trending|rising|falling|appreciat\w*|depreciat\w*|prices? (?:are |is )?(?:up|down|going))", re.I)


def rule_intents(message):
    """Intents whose regex matched, in AGENTS_ORDER. Empty means the rules can't decide."""
    found = {k for k, pattern in RULES.items() if re.search(pattern, message, re.I)}
    # "what does days on market mean" names a market term but asks for a definition, not statistics.
    # Keep market only on a clear statistics ask ("explain DOM and is the market rising in Irvine").
    if {"knowledge", "market"} <= found and DEFINITIONAL.search(message) and not STRONG_MARKET.search(message):
        found.discard("market")
    return [k for k in AGENTS_ORDER if k in found]


def classify_with_gemini(message, client=None):
    """One Gemini call: which of the five agents does this message need? Raises on any API error."""
    from typing import List, Literal

    from google import genai
    from google.genai import types
    from pydantic import BaseModel

    class Routing(BaseModel):
        intents: List[Literal["search", "market", "recommend", "knowledge", "email"]]

    if client is None:
        from parse_query import MODEL, load_env

        load_env()
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    else:
        MODEL = "mock"
    system = (
        "You route messages for a California real estate assistant. Return every agent needed:\n"
        "search = find active listings (city, price, beds...). market = sold-price statistics, trends, inventory.\n"
        "recommend = listings similar to one already shown. knowledge = definitions of real estate / MLS terms.\n"
        "email = draft an email. Return an empty list if the message is none of these."
    )
    config = types.GenerateContentConfig(
        system_instruction=system, response_mime_type="application/json", response_schema=Routing, temperature=0,
    )
    resp = client.models.generate_content(model=MODEL, contents=message, config=config)
    raw = resp.parsed.intents if resp.parsed else json.loads(resp.text)["intents"]
    return [k for k in AGENTS_ORDER if k in set(raw)]


def route(message, classifier=None):
    """-> (intents, how). how is 'rules', 'gemini', or 'unclear' (Gemini failed or found nothing)."""
    command = normalize(message)
    if command in NEXT_COMMANDS or command in RESET_COMMANDS:
        return ["search"], "rules"
    intents = rule_intents(message)
    if intents:
        return intents, "rules"
    try:
        intents = (classifier or classify_with_gemini)(message)
    except Exception as e:  # rate limit, no key, network: never crash a user's turn over routing
        print(f"[router] Gemini classification failed: {e}", file=sys.stderr)
        return [], "unclear"
    return (intents, "gemini") if intents else ([], "unclear")


def intent_label(intents):
    return "mixed" if len(intents) > 1 else intents[0] if intents else "unclear"


# ---------------------------------------------------------------- shared context

class Context:
    """What every agent gets. `filters()` parses the message once, no matter how many agents ask."""

    def __init__(self, message, user_id, intents, parser=None):
        self.message, self.user_id, self.intents = message, user_id, intents
        self._parser, self._filters, self._lock = parser, None, threading.Lock()
        self.prior = {}  # agent key -> result, filled in for emailDraft after the others finish

    def filters(self):
        """Parser output for this message (Gemini, once). Raises if parsing fails."""
        with self._lock:
            if self._filters is None:
                parser = self._parser
                if parser is None:
                    from parse_query import parse_property_query as parser
                self._filters = parser(self.message)
            return self._filters


# ---------------------------------------------------------------- agents
# Each takes a Context and returns {"text": str, "data": ...}. Raising is fine: the runner catches it.

def _city_median(city):
    from market.stats import city_summary

    s = city_summary(city)
    return s.get("median_close_price") if s.get("has_data", True) else None


def search_agent(ctx):
    from search.search_listings import format_property_card, search_active_listings

    command = normalize(ctx.message)
    session = get_session(ctx.user_id)
    note = ""

    if command in RESET_COMMANDS:
        clear_session(ctx.user_id)
        return {"text": "Okay, starting over. What are you looking for?", "data": {"reset": True}}
    if command in NEXT_COMMANDS:
        if session["last_page"] == 0:
            return {"text": "There's no search yet. Tell me a city and a budget to get started.", "data": None}
        page = session["last_page"] + 1
    else:
        session = merge_filters(session, ctx.filters())
        page = 1

    if session["city"] is None:
        update_session(ctx.user_id, {f: session[f] for f in FILTER_FIELDS})
        return {"text": "Which city would you like to search in?", "data": {"needs": "city"}}

    # "affordable" with no number: use the city's median sold price as the ceiling, and say so.
    if session["max_price"] is None and re.search(r"\b(affordable|cheap|budget|inexpensive)\b", ctx.message, re.I):
        median = _city_median(session["city"])
        if median:
            session["max_price"] = int(median)
            note = (f"No budget given, so \"affordable\" means at or below {session['city']}'s median sold price "
                    f"(${median:,.0f}).\n")

    filters = {f: session[f] for f in FILTER_FIELDS}
    rows = search_active_listings(filters, page, PAGE_SIZE)
    if not rows:
        if page == 1:
            # An empty search must not leave the previous search's listings behind: "homes like the first one"
            # would otherwise recommend against a listing the user is no longer looking at. last_page=1 (not 0)
            # because a search did run, so "more" answers "that's all" instead of "no search yet".
            update_session(ctx.user_id, {**filters, "last_results": [], "last_page": 1})
        text = ("That's all the listings I have for this search. Say \"reset\" to start a new one." if page > 1
                else "No active listings match those filters. Try a higher price or fewer requirements.")
        return {"text": note + text, "data": {"listings": []}}

    update_session(ctx.user_id, {**filters, "last_results": rows, "last_page": page, "asked_followup": True})
    cards = "\n\n".join(format_property_card(r) for r in rows)
    return {
        "text": f"{note}Page {page}: {len(rows)} listings in {session['city']}\n\n{cards}\n\nSay \"more\" for the next page.",
        "data": {"listings": rows, "page": page, "filters": filters},
    }


def _trend_headline(t):
    """One sentence on direction from a price_trend() result. Drops the partial first/last month."""
    months = t["trend"][1:-1] if len(t["trend"]) >= 8 else t["trend"]
    if len(months) < 6:
        return "Not enough monthly data to call a direction."

    def avg(ms):  # sales-weighted
        return sum(m["avg_price"] * m["sales"] for m in ms) / sum(m["sales"] for m in ms)

    recent, before = months[-3:], months[-6:-3]
    change = (avg(recent) / avg(before) - 1) * 100
    word = "rising" if change > 1 else "falling" if change < -1 else "flat"
    yoy = months[-1]["yoy_pct"]
    yoy_txt = f"; {months[-1]['month']} is {yoy:+.1f}% vs a year earlier" if yoy is not None else ""
    return (f"Prices are {word}: the last 3 full months ({recent[0]['month']} to {recent[-1]['month']}) averaged "
            f"{change:+.1f}% vs the 3 months before{yoy_txt}.")


def market_agent(ctx):
    from market.cli import format_inventory, format_summary
    from market.stats import DEFAULT_SUBTYPE, city_summary, inventory, price_trend

    session = get_session(ctx.user_id)
    parsed = ctx.filters()
    city = parsed.get("city") or session["city"]
    if not city:
        return {"text": "Which city should I pull market stats for?", "data": {"needs": "city"}}
    subtype = parsed.get("property_type") or DEFAULT_SUBTYPE

    summary = city_summary(city, subtype)
    trend = price_trend(city, subtype)
    lines = []
    if not summary.get("has_data", True) or not trend.get("has_data"):
        return {"text": summary.get("message") or trend.get("message") or f"No sold data for {city}.",
                "data": {"summary": summary, "trend": trend}}
    lines += [format_summary(summary), "", _trend_headline(trend)]
    data = {"summary": summary, "trend": trend}
    if re.search(r"\b(inventory|supply)\b", ctx.message, re.I):
        inv = inventory(city, subtype)
        data["inventory"] = inv
        lines += ["", format_inventory(inv)]
    lines.append(f"(Sold data runs through {summary['window_end']}.)")
    return {"text": "\n".join(lines), "data": data}


ORDINALS = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "fourth": 3, "4th": 3, "fifth": 4, "5th": 4}


def recommend_agent(ctx):
    from recommend.recommend import format_result, recommend

    results = get_session(ctx.user_id)["last_results"]
    if not results:
        return {"text": "I need a listing to compare against. Run a search first, then ask for similar homes.", "data": None}

    listing_id = None
    m = re.search(r"(?:#|\bid\s*|\blisting\s*)(\d+)\b", ctx.message, re.I)
    if m:
        listing_id = int(m.group(1))
    else:
        pick = next((i for w, i in ORDINALS.items() if re.search(rf"\b{w}\b", ctx.message, re.I)), 0)
        listing_id = results[min(pick, len(results) - 1)]["id"]

    res = recommend(listing_id, top_k=5)
    return {"text": format_result(res), "data": res}


def knowledge_agent(ctx):
    from rag import index
    from rag.answer import RateLimited, rag_answer

    chunks = index.retrieve(ctx.message)
    sources = ", ".join(sorted({c["source"] for c in chunks}))
    try:
        answer = rag_answer(ctx.message, chunks)
    except RateLimited as e:
        top = chunks[0]
        return {"text": f"({e})\nBest matching passage [{top['source']}]: {top['text'][:400]}",
                "data": {"chunks": chunks, "error": str(e)}}
    return {"text": f"{answer}\n(Sources: {sources})", "data": {"answer": answer, "chunks": chunks}}


def email_agent(ctx):
    """DRAFT ONLY. Builds text and returns it for human approval. Nothing here can send: no SMTP, no HTTP."""
    to = re.search(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", ctx.message)
    context = "\n\n".join(r["text"] for k, r in ctx.prior.items() if r.get("ok"))
    lines = ["Hi,", "", "Following up on your request." if not context else "Here is what I found for you:"]
    if context:
        lines += ["", context]
    lines += ["", "Let me know if you'd like to see any of these in person.", "", "Best regards"]
    draft = {
        "to": to.group(0) if to else None,
        "subject": "Your property search follow-up",
        "body": "\n".join(lines),
        "request": ctx.message,
    }
    return {"text": f"DRAFT (pending approval, not sent):\nTo: {draft['to'] or '(no recipient given)'}\n"
                    f"Subject: {draft['subject']}\n\n{draft['body']}",
            "data": {"draft": draft, "status": "pending_approval"}}


AGENTS = {
    "search": search_agent, "market": market_agent, "recommend": recommend_agent,
    "knowledge": knowledge_agent, "email": email_agent,
}


# ---------------------------------------------------------------- orchestration

def run_agent(key, ctx):
    """Run one agent; a failure becomes an error result instead of taking the others down."""
    try:
        out = AGENTS[key](ctx)
        return {"agent": AGENT_NAMES[key], "ok": True, "text": out["text"], "data": out.get("data")}
    except Exception as e:
        return {"agent": AGENT_NAMES[key], "ok": False, "text": f"{AGENT_NAMES[key]} failed: {e}", "error": str(e), "data": None}


def merge(intents, results):
    """Combine agent texts. A single agent's text is returned as is; several get headed sections."""
    if len(intents) == 1:
        return results[intents[0]]["text"]
    return "\n\n".join(f"== {AGENT_NAMES[k]} ==\n{results[k]['text']}" for k in intents)


def orchestrate(message, user_id, classifier=None, parser=None):
    """
    Route `message` and return {"intent", "intents", "routing", "results": {agent: result}, "reply"}.
    A draft email, if any, is also at result["draft"] / result["status"] (always "pending_approval").
    """
    intents, how = route(message, classifier)
    if not intents:
        return {
            "intent": "unclear", "intents": [], "routing": how, "results": {},
            "reply": "I'm not sure what you're after. I can search listings, give market stats, find similar "
                     "homes, explain real estate terms, or draft an email. Could you rephrase?",
        }

    ctx = Context(message, user_id, intents, parser)
    first = [k for k in intents if k != "email"]
    results = {}
    if len(first) > 1:  # mixed: independent agents in parallel
        with ThreadPoolExecutor(max_workers=len(first)) as pool:
            for k, r in zip(first, pool.map(lambda k: run_agent(k, ctx), first)):
                results[k] = r
    else:
        for k in first:
            results[k] = run_agent(k, ctx)
    if "email" in intents:  # needs the others' output for its body
        ctx.prior = dict(results)
        results["email"] = run_agent("email", ctx)

    out = {
        "intent": intent_label(intents), "intents": intents, "routing": how,
        "results": {AGENT_NAMES[k]: results[k] for k in intents},
        "reply": merge(intents, results),
    }
    if "email" in intents and results["email"]["ok"] and isinstance(results["email"]["data"], dict):
        out.update(results["email"]["data"])  # draft + status
    return out


def main():
    ap = argparse.ArgumentParser(description="Route one message across the five real estate agents.")
    ap.add_argument("message")
    ap.add_argument("--user", default="cli", help="user id (selects the saved session)")
    ap.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = ap.parse_args()

    out = orchestrate(args.message, args.user)
    if args.json:
        print(json.dumps(out, indent=2, default=str))
        return
    agents = ", ".join(r["agent"] for r in out["results"].values()) or "none"
    print(f"[intent: {out['intent']} | routed by {out['routing']} | agents: {agents}]\n")
    print(out["reply"])


if __name__ == "__main__":
    main()
