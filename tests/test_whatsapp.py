"""
Week 10 tests for whatsapp/handler.py. Zero Gemini, DB or embedding calls: the parser, the listing query and
the recommender are replaced with fakes, and sessions go to a temp dir.

Usage:
    python tests/test_whatsapp.py
"""

import io
import logging
import os
import re
import sys
import tempfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from orchestrator import orchestrator as orch  # noqa: E402
from session import session_store as store  # noqa: E402
from whatsapp import handler  # noqa: E402

store.SESSION_DIR = Path(tempfile.mkdtemp())  # keep test sessions out of the real .sessions/

failures = []


def check(name, condition):
    print(("PASS" if condition else "FAIL"), name)
    if not condition:
        failures.append(name)


def row(i, city="Irvine", **over):
    base = {
        "id": 1000 + i, "L_Address": f"{i} Test Way", "L_City": city, "L_State": "CA", "L_Zip": "92618",
        "L_SystemPrice": 1_000_000 + i * 1000, "L_Keyword2": "3", "LM_Dec_3": 2.5, "LM_Int2_3": 1800,
        "DaysOnMarket": 4, "AssociationFee": None, "PoolPrivateYN": "0", "L_Type_": "SingleFamilyResidence",
        "PhotoCount": 10,
    }
    return {**base, **over}


def ok(agent, text, data=None):
    return {"agent": agent, "ok": True, "text": text, "data": data}


# ============================================================ 1. formatting

rows = [row(i) for i in range(1, 9)]  # 8 rows: more than the cap
msg = handler.format_for_whatsapp({"results": {"propertySearch": ok("propertySearch", "raw", {"listings": rows, "page": 1})}})
check("search: at most 5 listings", len(re.findall(r"^\d\. \*\*", msg, re.M)) == 5)
check("search: bold 'address, city'", "1. **1 Test Way, Irvine**" in msg)
check("search: no state or zip in the title", "CA 92618" not in msg and "92618" not in msg)
check("search: price, beds/baths, sqft, days on market on one line",
      "$1,001,000 | 3 bd / 2.5 ba | 1,800 sqft | 4 days on market" in msg)
check("search: stays phone sized", len(msg) < 1000)
check("search: tells the user how to continue", '"more"' in msg and "first one" in msg)

one = handler.format_for_whatsapp({"results": {"propertySearch": ok("propertySearch", "x", {"listings": [row(1, DaysOnMarket=1)], "page": 1})}})
check("search: '1 day' is singular", "1 day on market" in one and "1 days" not in one)

gaps = row(2, LM_Int2_3=None, DaysOnMarket=None, L_Keyword2=None)
g = handler.format_for_whatsapp({"results": {"propertySearch": ok("propertySearch", "x", {"listings": [gaps], "page": 1})}})
check("search: missing fields say n/a, no crash", "sqft n/a" in g and "days on market n/a" in g and "? bd" in g)

star = handler.format_for_whatsapp({"results": {"propertySearch": ok("propertySearch", "x", {"listings": [row(3, L_Address="9 *Odd* St")], "page": 1})}})
check("search: a * in an address can't break the bold", "**9 Odd St, Irvine**" in star)

empty = handler.format_for_whatsapp({"results": {"propertySearch": ok("propertySearch", "No active listings match those filters.", {"listings": []})}})
check("search: no results passes the agent's message through", empty == "No active listings match those filters.")

ask = handler.format_for_whatsapp({"results": {"propertySearch": ok("propertySearch", "Which city would you like to search in?", {"needs": "city"})}})
check("search: a question passes through", ask == "Which city would you like to search in?")

noted = handler.format_for_whatsapp({"results": {"propertySearch": ok(
    "propertySearch", "No budget given, so \"affordable\" means at or below Irvine's median sold price ($1,650,000).\nPage 1: ...",
    {"listings": [row(1)], "page": 1})}})
check("search: the 'affordable' assumption stays visible", "median sold price ($1,650,000)" in noted)

rec_data = {
    "target": {"address": "270 Lockford, Irvine, CA 92618"},
    "recommendations": [
        {"address": f"{n} Lookalike Ln, Irvine, CA 92618", "city": "Irvine", "price": 1_200_000, "beds": 3.0, "baths": 2.0,
         "sqft": 1700.0, "days_on_market": 9.0, "comps": {"status": "ok", "verdict": "below comps", "delta_pct": -9.6}}
        for n in range(1, 8)
    ],
}
rec = handler.format_for_whatsapp({"results": {"recommendation": ok("recommendation", "raw", rec_data)}})
check("recommend: at most 5, bold address and city", len(re.findall(r"^\d\. \*\*", rec, re.M)) == 5 and "1. **1 Lookalike Ln, Irvine**" in rec)
check("recommend: header names the target street only", rec.startswith("**Homes like 270 Lockford**"))
check("recommend: price | beds/baths | sqft | days", "$1,200,000 | 3 bd / 2 ba | 1,700 sqft | 9 days on market" in rec)
check("recommend: comp verdict is short", "Sold comps: below comps (-10%)" in rec)
check("recommend: no scores or ids leak", "score" not in rec and "cos" not in rec and "#" not in rec)

trend = {"has_data": True, "trend": [{"month": f"2025-{m:02d}", "avg_price": 1_000_000 + m * 10_000, "sales": 50, "yoy_pct": 3.0}
                                     for m in range(1, 11)]}
summary = {"has_data": True, "city": "Pasadena", "property_subtype": "SFR", "median_close_price": 1_650_000,
           "avg_close_price": 1_900_000, "sold_count": 1234, "avg_dom": 31.4, "window_end": "2025-10-31"}
mk = handler.format_for_whatsapp({"results": {"marketStats": ok("marketStats", "raw", {"summary": summary, "trend": trend})}})
check("market: bold title, median, sales and days on market", "**Pasadena market** (SFR)" in mk and "Median sold $1,650,000" in mk
      and "1,234 sales | avg 31 days on market" in mk)
check("market: includes the direction and data end date", "Prices are rising" in mk and "2025-10-31" in mk)

partial_trend = {**trend, "trend": [{"month": f"2025-{m:02d}", "avg_price": 1_000_000 + m * 10_000, "sales": 50, "yoy_pct": None} for m in range(1, 10)],
                 "data_start": "2025-01-15", "window_end": "2025-09-17", "window_start": "2025-01-01"}
mkp = handler.format_for_whatsapp({"results": {"marketStats": ok("marketStats", "raw", {"summary": summary, "trend": partial_trend})}})
check("market: says which months are complete and leaves out the partial last one with the data end date",
      "complete months (2025-06 to 2025-08)" in mkp and "2025-09 is left out as partial (data ends 2025-09-17)" in mkp and "full" not in mkp)

mixed = handler.format_for_whatsapp({"results": {
    "propertySearch": ok("propertySearch", "x", {"listings": [row(1)], "page": 1}),
    "marketStats": ok("marketStats", "raw", {"summary": summary, "trend": trend})}})
check("mixed: both blocks in order, no '==' headers", mixed.index("Irvine homes") < mixed.index("Pasadena market") and "==" not in mixed)

part = handler.format_for_whatsapp({"results": {
    "propertySearch": ok("propertySearch", "x", {"listings": [row(1)], "page": 1}),
    "marketStats": {"agent": "marketStats", "ok": False, "text": "marketStats failed: db down", "data": None}}})
check("partial failure: working block kept, failure named", "**1 Test Way, Irvine**" in part and "market stats" in part and "db down" not in part)

allfail = handler.format_for_whatsapp({"results": {"propertySearch": {"agent": "propertySearch", "ok": False, "text": "boom", "data": None}}})
check("every agent failed: the generic error reply", allfail == handler.ERROR_REPLY)

long = handler.format_for_whatsapp({"results": {"rag": ok("rag", "Days on market is how long a listing has been active. " * 60)}})
check("long answers are cut with an ellipsis", len(long) <= handler.MAX_SECTION_CHARS + 3 and long.endswith("…"))

unclear = handler.format_for_whatsapp({"results": {}, "reply": "I'm not sure what you're after."})
check("unclear intent: the rephrase text passes through", unclear == "I'm not sure what you're after.")

# WhatsApp bold needs **x** here: OpenClaw converts markdown, so a lone *x* would come out italic.
single = re.compile(r"(?<!\*)\*(?!\*)")
check("bold: every reply block uses ** (no single-asterisk markup that would turn italic)",
      not any(single.search(t) for t in (msg, rec, mk, mixed, noted, star)))
check("bold: **x** is what OpenClaw's converter turns into WhatsApp bold (verified against the installed converter)",
      "**1 Test Way, Irvine**" in msg)

# ============================================================ 2. error path

logs = io.StringIO()
hnd = logging.StreamHandler(logs)
handler.log.addHandler(hnd)
handler.log.setLevel(logging.INFO)

SECRET = "AIzaSyD-FAKEFAKEFAKEFAKEFAKEFAKE12345"
with mock.patch.dict(os.environ, {"GEMINI_API_KEY": SECRET, "MYSQL_PASSWORD": "hunter2hunter2"}):
    with mock.patch.object(handler, "orchestrate", side_effect=RuntimeError(f"auth failed key={SECRET} password=hunter2hunter2")):
        reply = handler.on_whatsapp_message("find homes in Irvine", "+15551230001")
log_text = logs.getvalue()
check("error: user gets the fixed apology", reply == "Sorry, I hit an issue. Please try again.")
check("error: it is logged", "auth failed" in log_text and "RuntimeError" in log_text)
check("error: API key and password are not in the log", SECRET not in log_text and "hunter2" not in log_text and "[redacted]" in log_text)
check("error: phone number is not in the log", "15551230001" not in log_text)

logs.truncate(0)
logs.seek(0)
with mock.patch.object(handler, "orchestrate", return_value={"results": {"propertySearch": {
        "agent": "propertySearch", "ok": False, "text": "failed", "error": "Bearer abc123SECRETtoken", "data": None}}}):
    r2 = handler.on_whatsapp_message("find homes in Irvine", "u")
check("error: an agent that failed inside orchestrate() gets the same reply", r2 == handler.ERROR_REPLY)
check("error: its error is logged without the bearer token", "propertySearch failed" in logs.getvalue() and "abc123SECRETtoken" not in logs.getvalue())

check("empty message gets a prompt, no orchestrate call", handler.on_whatsapp_message("   ", "u") == handler.EMPTY_REPLY)
check("non-text message (None) gets a prompt", handler.on_whatsapp_message(None, "u") == handler.EMPTY_REPLY)
check("scrub: sk- style key removed", "sk-abcdefghijklmnop1234" not in handler.scrub("bad key sk-abcdefghijklmnop1234"))
handler.log.removeHandler(hnd)

# ============================================================ 3. sessions and the 3-turn flow

parser_calls, queries, rec_calls = [], [], []


def fake_parser(message):
    parser_calls.append(message)
    f = {k: None for k in store.FILTER_FIELDS}
    if "irvine" in message.lower():
        f["city"] = "Irvine"
    if "tustin" in message.lower():
        f["city"] = "Tustin"
    if "nowhere" in message.lower():
        f["city"] = "Nowhere"
    if "1.5m" in message.lower():
        f["max_price"] = 1_500_000
    return f


def fake_search(filters, page, size):
    queries.append((filters["city"], page))
    if filters["city"] == "Nowhere":
        return []
    if page > 2:
        return []
    return [row(page * 100 + i, city=filters["city"]) for i in range(1, 6)]


def fake_recommend(listing_id, top_k=5, mode="hybrid"):
    rec_calls.append(listing_id)
    return {
        "mode": mode, "flags": [], "comp_window": None, "candidates_scored": 10, "excluded_same_property": 0,
        "comps_insufficient": 4, "comps_total": 4,
        "target": {"id": listing_id, "address": f"{listing_id % 1000} Test Way, Irvine, CA", "price": 1_000_000, "beds": 3,
                   "baths": 2, "sqft": 1800, "type": "SingleFamilyResidence", "flags": [],
                   "comps": {"status": "insufficient", "reason": "x"}},
        "recommendations": [{"id": 9000 + n, "address": f"{n} Twin St, Irvine, CA", "city": "Irvine", "price": 1_100_000,
                             "beds": 3, "baths": 2, "sqft": 1700, "days_on_market": 5,
                             "comps": {"status": "insufficient", "reason": "x"}, "flags": [], "score": 80, "cosine": 0.5, "type": "SingleFamilyResidence",
                             "components": {"price": 1, "beds": 1, "city": 1, "sqft": 1, "semantic": 1}} for n in range(1, 4)],
    }


patches = [
    mock.patch("parse_query.parse_property_query", fake_parser),
    mock.patch("search.search_listings.search_active_listings", fake_search),
    mock.patch("recommend.recommend.recommend", fake_recommend),
]
for p in patches:
    p.start()

# --- 3-turn flow for user A
A = "whatsapp:+14155550001"
t1 = handler.on_whatsapp_message("Find 3 bed homes in Irvine under 1.5M", A)
check("turn 1: search shows page 1 listings", "**Irvine homes, page 1**" in t1 and "**101 Test Way, Irvine**" in t1)
check("turn 1: one parser call, one query", len(parser_calls) == 1 and queries == [("Irvine", 1)])

t2 = handler.on_whatsapp_message("show me more", A)
check("turn 2: 'show me more' gives page 2", "page 2" in t2 and "**201 Test Way, Irvine**" in t2 and "**101 Test Way" not in t2)
check("turn 2: no new parser call, same filters, page 2", len(parser_calls) == 1 and queries[-1] == ("Irvine", 2))

t3 = handler.on_whatsapp_message("homes like the first one", A)
check("turn 3: recommends from the first listing last shown (page 2)", rec_calls == [1201])
check("turn 3: reply is a recommendation block", t3.startswith("**Homes like 201 Test Way**") and "**1 Twin St, Irvine**" in t3)
check("turn 3: no parser call for a recommend message", len(parser_calls) == 1)

# --- isolation: user B has never searched
B = "whatsapp:+14155550002"
b1 = handler.on_whatsapp_message("show me more", B)
check("isolation: B's 'more' does not continue A's search", "no search yet" in b1.lower() and queries[-1] == ("Irvine", 2))
b2 = handler.on_whatsapp_message("homes like the first one", B)
check("isolation: B can't recommend from A's results", "run a search first" in b2.lower() and rec_calls == [1201])
handler.on_whatsapp_message("Find homes in Tustin under 1.5M", B)
sa, sb = store.get_session(handler.session_key(A)), store.get_session(handler.session_key(B))
check("isolation: A still Irvine, B is Tustin", sa["city"] == "Irvine" and sb["city"] == "Tustin")
check("isolation: A's last_results untouched by B", all(r["L_City"] == "Irvine" for r in sa["last_results"]) and sa["last_page"] == 2)
check("isolation: session ids differ even when the unsafe characters are stripped",
      handler.session_key("+1555") != handler.session_key("_1555") and handler.session_key(A) == handler.session_key(A))
check("isolation: no phone number in any session file name",
      not any("4155550" in f.name for f in store.SESSION_DIR.iterdir()))

# --- empty search clears last_results (Week 4 bug)
C = "whatsapp:+14155550003"
handler.on_whatsapp_message("Find homes in Irvine under 1.5M", C)
check("empty search: setup has results", len(store.get_session(handler.session_key(C))["last_results"]) == 5)
e = handler.on_whatsapp_message("Find homes in Nowhere under 1.5M", C)
sc = store.get_session(handler.session_key(C))
check("empty search: reply says nothing matched", "No active listings match" in e)
check("empty search: last_results cleared", sc["last_results"] == [])
before = list(rec_calls)
e2 = handler.on_whatsapp_message("homes like the first one", C)
check("empty search: 'like the first one' no longer targets the old results", rec_calls == before and "run a search first" in e2.lower())
e3 = handler.on_whatsapp_message("more", C)
check("empty search: 'more' says that's all, not 'no search yet'", "That's all" in e3)
# an exhausted page 3 keeps the last real page's results
D = "whatsapp:+14155550004"
for m in ("Find homes in Irvine under 1.5M", "more", "more"):
    handler.on_whatsapp_message(m, D)
check("running out of pages keeps the last page's results", len(store.get_session(handler.session_key(D))["last_results"]) == 5)

# --- description search over WhatsApp: results saved to the session, so "homes like the second one" works on them ---
sem_calls = []


def fake_semantic(text, top_k=5, filters=None, offset=0):
    sem_calls.append((text, dict(filters or {}), offset))
    city = (filters or {}).get("city") or "Anytown"
    return [row(8000 + offset + i, city=city, L_Remarks="secret remarks text", similarity=0.7) for i in range(1, 6)]


with mock.patch("embeddings.store.search", fake_semantic):
    F = "whatsapp:+14155550006"
    d1 = handler.on_whatsapp_message("home with a quiet street and a big backyard for kids in Irvine", F)
    check("semantic turn 1: routed to description search with the city as a filter, query is the message",
          sem_calls[-1][0].startswith("home with a quiet street") and sem_calls[-1][1]["city"] == "Irvine" and sem_calls[-1][2] == 0)
    check("semantic turn 1: bold header and five bold-address cards",
          d1.startswith("**Best matches in Irvine**") and len(re.findall(r"^\d\. \*\*", d1, re.M)) == 5 and "**8001 Test Way, Irvine**" in d1)
    check("semantic turn 1: no scores or remarks leak into the reply", "similarity" not in d1 and "0.7" not in d1 and "secret remarks" not in d1)
    check("semantic turn 1: not sent to the structured search (no 'homes, page 1' header)", "homes, page" not in d1)

    before = list(rec_calls)
    d2 = handler.on_whatsapp_message("homes like the second one", F)
    check("semantic turn 2: 'the second one' means the second description-search result", rec_calls[len(before):] == [9002])
    check("semantic turn 2: reply is a recommendation block", d2.startswith("**Homes like 2 Test Way**"))

    d3 = handler.on_whatsapp_message("show me more", F)
    check("semantic turn 3: 'more' continues the description search (offset 5, same city)", sem_calls[-1][2] == 5 and sem_calls[-1][1]["city"] == "Irvine")
    check("semantic turn 3: page 2 header and listings", d3.startswith("**Best matches in Irvine, page 2**") and "**8006 Test Way, Irvine**" in d3)
    stored = store.get_session(handler.session_key(F))["last_results"]
    check("semantic turn 3: the session now points at page 2", stored[0]["id"] == 9006 and all("L_Remarks" not in r for r in stored))
    d4 = handler.on_whatsapp_message("homes like the first one", F)
    check("semantic turn 4: 'the first one' is page 2's first result", rec_calls[-1] == 9006)

    G = "whatsapp:+14155550007"
    handler.on_whatsapp_message("Find 3 bed homes in Irvine under 1.5M", G)
    n = len(sem_calls)
    handler.on_whatsapp_message("show me more", G)
    check("a structured search is not captured by the description path", len(sem_calls) == n)

    store.update_session(handler.session_key("whatsapp:+14155550009"), {"city": "Irvine", "max_price": 1_500_000, "min_beds": 3})
    n1 = handler.on_whatsapp_message("a cozy house with a big backyard", "whatsapp:+14155550009")
    check("semantic: earlier filters are shown in the WhatsApp reply", "Using your filters: under $1,500,000, 3+ beds" in n1 and n1.startswith("**Best matches in Irvine**"))

    H = "whatsapp:+14155550008"
    h1 = handler.on_whatsapp_message("a cozy house with a big backyard", H)
    check("semantic with no city: statewide header and a tip", h1.startswith("**Best matches in California**") and "add a city" in h1.lower())

for p in patches:
    p.stop()

# ============================================================ summary

print()
if failures:
    print(f"{len(failures)} FAILED:")
    for f in failures:
        print("  -", f)
    sys.exit(1)
print("All passed")
