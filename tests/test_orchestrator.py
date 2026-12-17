"""
Week 9 tests for orchestrator/orchestrator.py. Zero Gemini, DB or embedding calls: the five agents are
replaced with fakes, and the Gemini classifier is a stub that counts how often it is called.

Usage:
    python tests/test_orchestrator.py
"""

import inspect
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from orchestrator import orchestrator as orch  # noqa: E402
from session import session_store as store  # noqa: E402

store.SESSION_DIR = Path(tempfile.mkdtemp())  # keep test sessions out of the real .sessions/
from email_agent import agent as email_store  # noqa: E402

email_store.DRAFT_DIR = Path(tempfile.mkdtemp())  # the real email agent saves drafts here, never in .email_drafts/

failures = []


def check(name, condition):
    print(("PASS" if condition else "FAIL"), name)
    if not condition:
        failures.append(name)


calls = []  # (agent key, message) in the order agents were started


def fake(key, text=None, delay=0.0, boom=False, data=None):
    def agent(ctx):
        calls.append((key, ctx.message))
        time.sleep(delay)
        if boom:
            raise RuntimeError("db down")
        return {"text": text or f"{key} output", "data": data}
    return agent


def fakes(**overrides):
    return mock.patch.dict(orch.AGENTS, {k: fake(k) for k in orch.AGENTS} | overrides)


gemini_calls = []


def stub_classifier(answer):
    def classifier(message):
        gemini_calls.append(message)
        return answer
    return classifier


def run(message, classifier=None, **overrides):
    calls.clear()
    gemini_calls.clear()
    with fakes(**overrides):
        return orch.orchestrate(message, "t", classifier=classifier or stub_classifier([]))


def agents_called():
    return [k for k, _ in calls]


# --- one test per intent: rules route it, and Gemini is never called ---
SINGLE = [
    ("search", "Find me 3 bedroom homes in Irvine under $1.5M", "propertySearch"),
    ("market", "What is the median price in Irvine?", "marketStats"),
    ("recommend", "Show me something similar to the first one", "recommendation"),
    ("knowledge", "What does DOM mean?", "rag"),
    ("email", "Draft an email to bob@example.com about these listings", "emailDraft"),
]
for intent, message, agent in SINGLE:
    out = run(message)
    check(f"{intent}: intent is '{intent}'", out["intent"] == intent)
    check(f"{intent}: only {agent} ran", list(out["results"]) == [agent] and agents_called() == [intent])
    check(f"{intent}: routed by rules, no Gemini call", out["routing"] == "rules" and gemini_calls == [])
    check(f"{intent}: reply is the agent's text", out["reply"] == f"{intent} output")

# --- phrasing that must not cross over ---
check("'average price of homes in X' is market only", run("average price of homes in Irvine")["intent"] == "market")
check("'what does days on market mean' is knowledge only", run("what does days on market mean")["intent"] == "knowledge")
check("'what is the market like in Irvine' is market", run("what is the market like in Irvine")["intent"] == "market")
check("'more' routes to search", run("more")["intent"] == "search")
check("'reset' routes to search", run("reset")["intent"] == "search")

# --- mixed: three queries ---
out = run("Find me affordable homes in Pasadena and tell me whether prices are rising")
check("mixed 1 (Pasadena): intent mixed", out["intent"] == "mixed")
check("mixed 1: search + market ran", set(agents_called()) == {"search", "market"})
check("mixed 1: reply has both sections, in order",
      out["reply"] == "== propertySearch ==\nsearch output\n\n== marketStats ==\nmarket output")
check("mixed 1: no Gemini call", gemini_calls == [])

out = run("Explain DOM and show me homes in Irvine under $900k")
check("mixed 2 (knowledge + search): both ran", out["intent"] == "mixed" and set(out["results"]) == {"propertySearch", "rag"})

out = run("Find 3 bed homes in Tustin, show the market trends there, and email me a summary at kris@example.com",
          email=fake("email", data={"draft": {}, "status": "pending_approval"}))
check("mixed 3 (search + market + email): all three", out["intents"] == ["search", "market", "email"])
check("mixed 3: email ran last", agents_called()[-1] == "email")
check("mixed 3: email draft is pending approval", out.get("status") == "pending_approval" and "draft" in out)

# --- parallel: two 0.4s agents finish in well under 0.8s, and really overlap ---
active, peak, lock = [0], [0], threading.Lock()


def slow(key):
    def agent(ctx):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.4)
        with lock:
            active[0] -= 1
        return {"text": key, "data": None}
    return agent


start = time.time()
run("Find me homes in Pasadena and is the market rising?", search=slow("search"), market=slow("market"))
check("mixed agents run in parallel", time.time() - start < 0.75 and peak[0] == 2)

# --- one agent failing does not lose the others ---
out = run("Find me homes in Pasadena and is the market rising?", market=fake("market", boom=True))
check("failed agent is reported, not raised", out["results"]["marketStats"]["ok"] is False)
check("other agent's result survives", out["results"]["propertySearch"]["ok"] and "search output" in out["reply"])
check("failed agent's error is in the reply", "marketStats failed: db down" in out["reply"])

# --- Gemini fallback: only when rules match nothing ---
out = run("Pasadena please", classifier=stub_classifier(["search"]))
check("ambiguous message calls Gemini once", len(gemini_calls) == 1 and out["routing"] == "gemini")
check("Gemini's intent is used", out["intent"] == "search" and agents_called() == ["search"])
out = run("Pasadena please", classifier=stub_classifier(["search", "market"]))
check("Gemini can return mixed", out["intent"] == "mixed")


def rate_limited(message):
    raise RuntimeError("429 RESOURCE_EXHAUSTED")


out = run("Pasadena please", classifier=rate_limited)
check("Gemini failure asks to rephrase instead of crashing", out["intent"] == "unclear" and calls == [])
out = run("Pasadena please", classifier=stub_classifier([]))
check("Gemini finding nothing is also unclear", out["intent"] == "unclear" and out["routing"] == "unclear")

# --- email stub is draft-only ---
ctx = orch.Context("Draft an email to bob@example.com", "t", ["email"])
ctx.prior = {"search": {"ok": True, "text": "123 Main St, $900,000"}}
res = orch.email_agent(ctx)
check("email returns pending_approval", res["data"]["status"] == "pending_approval")
check("email picks up the recipient", res["data"]["draft"]["to"] == "bob@example.com")
check("email draft quotes the other agents' results", "123 Main St, $900,000" in res["data"]["draft"]["body"])
source = inspect.getsource(orch.email_agent) + inspect.getsource(orch)
check("email path has no send capability", not any(w in source for w in ("smtplib", "sendmail", "requests.", "urllib")))

# --- recommend uses the session's last results (real agent, recommend() mocked) ---
store.SESSION_DIR.mkdir(exist_ok=True)
store.update_session("rec", {"last_results": [{"id": 11}, {"id": 22}, {"id": 33}]})
fake_result = {"mode": "hybrid", "target": {}, "recommendations": []}
with mock.patch("recommend.recommend.recommend", return_value=fake_result) as rec, \
        mock.patch("recommend.recommend.format_result", return_value="formatted"):
    orch.recommend_agent(orch.Context("show me similar homes", "rec", ["recommend"]))
    check("recommend defaults to the first last result", rec.call_args.args[0] == 11)
    orch.recommend_agent(orch.Context("something like the third one", "rec", ["recommend"]))
    check("recommend honors 'the third one'", rec.call_args.args[0] == 33)
    orch.recommend_agent(orch.Context("similar to #22", "rec", ["recommend"]))
    check("recommend honors an explicit #id", rec.call_args.args[0] == 22)
out = orch.recommend_agent(orch.Context("similar homes", "nobody", ["recommend"]))
check("recommend with no session results asks for a search first", "search first" in out["text"].lower() and out["data"] is None)

# --- search agent: one parser call shared by the whole message, saved to the session ---
parser_calls = []


def parser(message):
    parser_calls.append(message)
    return {f: None for f in store.FILTER_FIELDS} | {"city": "Pasadena"}


rows = [{"id": 1, "L_Address": "1 A St", "L_City": "Pasadena", "L_State": "CA", "L_Zip": "91101", "L_Type_": "House",
         "L_SystemPrice": 800000, "L_Keyword2": 3, "LM_Dec_3": 2, "LM_Int2_3": 1500, "AssociationFee": None,
         "DaysOnMarket": 5, "PoolPrivateYN": "0", "ViewYN": "0", "PhotoCount": 4}]
with mock.patch("search.search_listings.search_active_listings", return_value=rows) as search, \
        mock.patch("market.stats.city_summary", return_value={"median_close_price": 1100000}):
    ctx = orch.Context("Find me affordable homes in Pasadena", "s1", ["search"], parser=parser)
    out = orch.search_agent(ctx)
    ctx.filters()
    check("filters are parsed once per message", len(parser_calls) == 1)
    check("'affordable' with no budget caps at the city median", search.call_args.args[0]["max_price"] == 1100000)
    check("the assumed budget is stated in the reply", "median sold price" in out["text"] and "$1,100,000" in out["text"])
    check("search saves last_results for recommend", store.get_session("s1")["last_results"][0]["id"] == 1)

    orch.search_agent(orch.Context("Find homes in Pasadena under $700k", "s2", ["search"], parser=lambda m: {
        f: None for f in store.FILTER_FIELDS} | {"city": "Pasadena", "max_price": 700000}))
    check("an explicit price beats the median", search.call_args.args[0]["max_price"] == 700000)

    out = orch.search_agent(orch.Context("Find me homes", "s3", ["search"], parser=lambda m: {f: None for f in store.FILTER_FIELDS}))
    check("search with no city asks for one", out["data"] == {"needs": "city"})

    orch.search_agent(orch.Context("more", "s1", ["search"]))
    check("'more' fetches page 2 with no parser call", search.call_args.args[1] == 2)

# --- market headline ---
months = [{"month": f"2024-{m:02d}", "sales": 10, "avg_price": p, "yoy_pct": None}
          for m, p in zip(range(1, 11), [1, 1, 1, 1, 1000, 1000, 1000, 1100, 1100, 1100])]
months[0]["avg_price"] = months[-1]["avg_price"] = 5  # partial edge months must be ignored
months[-2]["yoy_pct"] = 4.0
check("trend headline says rising", orch._trend_headline({"trend": months}).startswith("Prices are rising"))
months = [dict(m, avg_price=p) for m, p in zip(months, [5, 1100, 1100, 1100, 1000, 1000, 1000, 900, 900, 5])]
check("trend headline says falling", orch._trend_headline({"trend": months}).startswith("Prices are falling"))
check("trend headline handles thin data", "Not enough" in orch._trend_headline({"trend": months[:4]}))

# --- headline labels the window honestly (Irvine: sold data runs 2026-03-18 to 2026-09-17) ---
def window_trend(prices, first="2026-03", data_start="2026-03-18", window_end="2026-09-17", window_start="2026-03-01"):
    y, m = map(int, first.split("-"))
    out = []
    for p in prices:
        out.append({"month": f"{y}-{m:02d}", "sales": 10, "avg_price": p, "yoy_pct": None})
        m += 1
        y, m = (y + 1, 1) if m == 13 else (y, m)
    return {"trend": out, "data_start": data_start, "window_end": window_end, "window_start": window_start}


irvine = window_trend([5, 1000, 1000, 1100, 1100, 1200, 5])  # Mar..Sep; both edge months are partial junk values
h = orch._trend_headline(irvine)
check("headline: data ends 09-17, so September is not called a full month", "2026-09" not in h.split("(")[1].split(")")[0] and "2026-09 is left out as partial (data ends 2026-09-17)" in h)
check("headline: the word 'full' is gone; it says 'complete'", "full" not in h and "complete months" in h)
check("headline: 5 complete months compare 2 vs 2 and name the real range", h.startswith("Prices are rising: the last 2 complete months (2026-07 to 2026-08)") and "vs the 2 months before" in h)
check("headline: the partial first month is explained too", "2026-03 is left out as partial (data starts 2026-03-18)" in h)

long = window_trend([5] + [1000] * 9 + [1100] * 3 + [7], first="2025-08", data_start="2025-08-12", window_end="2026-09-17")
hl = orch._trend_headline(long)
check("headline: 14 months of data, last month still partial: it is excluded (the old rule kept it once there were 8+ months)",
      "2026-09 is left out as partial" in hl and "(2026-06 to 2026-08)" in hl and hl.startswith("Prices are rising: the last 3 complete months"))
done = window_trend([1000, 1000, 1000, 1100, 1100, 1100, 1100], data_start="2026-03-01", window_end="2026-09-30", window_start="2026-02-01")
hd = orch._trend_headline(done)
check("headline: a window that covers whole months excludes nothing and says nothing about partials", "partial" not in hd and "(2026-07 to 2026-09)" in hd and "last 3 complete" in hd)
few = window_trend([5, 1000, 1000, 1100])  # Mar..Jun: March is partial, so 3 complete months
hf = orch._trend_headline(few)
check("headline: too few complete months says so, with the count", hf.startswith("Not enough complete months") and "3 complete" in hf and "at least 4" in hf)
check("headline: with no window dates the edges are assumed partial and the sentence says so",
      "left out in case they are partial" in orch._trend_headline({"trend": months}))
tight = window_trend([1000, 1000, 1100, 1100], first="2026-04", data_start="2026-04-01", window_end="2026-07-31", window_start="2026-03-01")
check("headline: exactly 4 complete months is enough (2 vs 2)", "last 2 complete months (2026-06 to 2026-07)" in orch._trend_headline(tight))

print(f"\n{len(failures)} failed" if failures else "\nAll passed")
sys.exit(1 if failures else 0)
