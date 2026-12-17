"""
Week 11 tests for the email agent. Zero real SMTP, Gemini, DB or embedding calls: smtplib.SMTP_SSL is mocked,
market stats and the recommender are fakes, and drafts and sessions go to temp dirs.

Usage:
    python tests/test_email.py
"""

import contextlib
import inspect
import io
import json
import logging
import os
import re
import sys
import tempfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from email_agent import agent, templates  # noqa: E402
from orchestrator import orchestrator as orch  # noqa: E402
from session import session_store as store  # noqa: E402
from whatsapp import handler  # noqa: E402

agent.DRAFT_DIR = Path(tempfile.mkdtemp())
store.SESSION_DIR = Path(tempfile.mkdtemp())

failures = []


def check(name, condition):
    print(("PASS" if condition else "FAIL"), name)
    if not condition:
        failures.append(name)


def raises(exc, fn, *a, **kw):
    try:
        fn(*a, **kw)
    except exc:
        return True
    except Exception as e:  # wrong kind of error
        print("   unexpected:", type(e).__name__, e)
        return False
    return False


PASSWORD = "gmail-app-pw-9x7q2m4k"
ENV = {"EMAIL_USER": "sender@example.com", "EMAIL_PASSWORD": PASSWORD, "EMAIL_DEFAULT_TO": "me@example.com",
       "WHATSAPP_APPROVERS": "+15550100001"}
os.environ.update(ENV)
os.environ.pop("EMAIL_BACKEND", None)  # .env may say local; the Gmail tests below must see the default (unset)

logs = io.StringIO()
lh = logging.StreamHandler(logs)
for name in ("email_agent", "whatsapp"):
    logging.getLogger(name).addHandler(lh)
    logging.getLogger(name).setLevel(logging.DEBUG)


def smtp_mock():
    """A stand-in for smtplib.SMTP_SSL that works as a context manager and records what it was asked to do."""
    m = mock.MagicMock()
    m.return_value.__enter__.return_value = m.return_value
    return m


def new_draft(to="a@example.com", subject="Hello", body="Body text"):
    return agent.draft_email(to, subject, body, template="t", requested_by="u")


# ============================================================ no send without approval

with mock.patch.object(agent.smtplib, "SMTP_SSL", smtp_mock()) as smtp:
    d = new_draft()
    check("draft: id is 6 hex characters", re.fullmatch(r"[0-9a-f]{6}", d["id"]) is not None)
    check("draft: status is pending_approval", d["status"] == "pending_approval" and agent.get_draft(d["id"])["status"] == "pending_approval")
    check("draft: saved to disk with owner-only permissions", (agent.DRAFT_DIR / f"{d['id']}.json").stat().st_mode & 0o077 == 0)
    check("draft: creating a draft never touches SMTP", not smtp.called)
    check("send: refused for a pending draft", raises(agent.NotApproved, agent.send_approved_email, d["id"]))
    check("send: SMTP never contacted without approval", not smtp.called)
    check("send: refused for an unknown draft id", raises(agent.InvalidDraft, agent.send_approved_email, "abcdef"))
    check("send: a path-like id can't escape the drafts folder", raises(agent.InvalidDraft, agent.send_approved_email, "../../etc"))

    # approve is separate from send
    a = agent.approve_draft(d["id"], approved_by="cli:test")
    check("approve: status approved, sends nothing", a["status"] == "approved" and not smtp.called)
    check("approve: needs a named approver", raises(agent.InvalidDraft, agent.approve_draft, new_draft()["id"], ""))

    sent = agent.send_approved_email(d["id"])
    inst = smtp.return_value
    check("send: approved draft is sent exactly once", sent["status"] == "sent" and inst.send_message.call_count == 1)
    check("send: logged in with the .env credentials", inst.login.call_args.args == ("sender@example.com", PASSWORD))
    msg = inst.send_message.call_args.args[0]
    check("send: one To, no Cc or Bcc", msg.get_all("To") == ["a@example.com"] and msg["Cc"] is None and msg["Bcc"] is None)
    check("send: envelope has a single recipient", inst.send_message.call_args.kwargs["to_addrs"] == ["a@example.com"])
    check("send: subject and body arrive as drafted", msg["Subject"] == "Hello" and "Body text" in msg.get_content())
    check("send: gmail SSL host and port", smtp.call_args.args[:2] == ("smtp.gmail.com", 465))
    check("send: a sent draft can't be sent again", raises(agent.NotApproved, agent.send_approved_email, d["id"]) and inst.send_message.call_count == 1)
    check("send: a sent draft can't be re-approved", raises(agent.InvalidDraft, agent.approve_draft, d["id"], "x"))

# ============================================================ editing voids approval

with mock.patch.object(agent.smtplib, "SMTP_SSL", smtp_mock()) as smtp:
    d = new_draft()
    agent.approve_draft(d["id"], "cli:test")
    e = agent.edit_draft(d["id"], body="Changed body")
    check("edit: an edit puts an approved draft back to pending", e["status"] == "pending_approval" and e["approved_fingerprint"] is None)
    check("edit: send refused after the edit", raises(agent.NotApproved, agent.send_approved_email, d["id"]) and not smtp.called)
    agent.approve_draft(d["id"], "cli:test")
    check("edit: approving the edited draft allows the send", agent.send_approved_email(d["id"])["status"] == "sent")

    # tampering with the file on disk (no edit_draft call) is caught by the content hash
    t = new_draft()
    agent.approve_draft(t["id"], "cli:test")
    f = agent.DRAFT_DIR / f"{t['id']}.json"
    data = json.loads(f.read_text())
    data["body"] = "Something the human never saw"
    f.write_text(json.dumps(data))
    smtp.reset_mock()
    check("tamper: changed content under an approved id is refused", raises(agent.NotApproved, agent.send_approved_email, t["id"]) and not smtp.called)
    check("tamper: and the approval is voided", agent.get_draft(t["id"])["status"] == "pending_approval")

    data = json.loads(f.read_text())
    data.update(status="approved", approved_fingerprint="0" * 64)
    f.write_text(json.dumps(data))
    check("tamper: a forged 'approved' status without a matching hash is refused", raises(agent.NotApproved, agent.send_approved_email, t["id"]))

    c = new_draft()
    agent.cancel_draft(c["id"])
    check("cancel: a cancelled draft can't be approved or sent",
          raises(agent.InvalidDraft, agent.approve_draft, c["id"], "x") and raises(agent.NotApproved, agent.send_approved_email, c["id"]))
    check("cancel: or edited", raises(agent.InvalidDraft, agent.edit_draft, c["id"], body="x"))

# ============================================================ recipients: valid, one only

good = {"a@example.com": "a@example.com", "  Kris.Arora+idx@Gmail.com ": "kris.arora+idx@gmail.com", "x_y@sub.example.co.uk": "x_y@sub.example.co.uk"}
check("recipient: valid addresses accepted and lower-cased", all(agent.validate_recipient(k) == v for k, v in good.items()))
bad = [
    "", "   ", None, 5, ["a@example.com"], "plainstring", "a@", "@example.com", "a@@example.com", "a@example", "a@example.c",
    "a@.com", "a@example..com", ".a@example.com", "a..b@example.com", "a@-example.com", "a b@example.com",
    "a@example.com, b@example.com", "a@example.com; b@example.com", "a@example.com b@example.com",
    "Bob <a@example.com>", "<a@example.com>", '"a"@example.com', "a@example.com\nBcc: evil@example.com",
    "a@example.com\r\nBcc: evil@example.com", "a@example.com\x00", "a@exa mple.com", "a" * 65 + "@example.com", "a@" + "b" * 250 + ".com",
]
check("recipient: every malformed address is rejected (%d cases)" % len(bad), all(raises(agent.InvalidRecipient, agent.validate_recipient, b) for b in bad))
check("recipient: draft_email rejects a list of recipients", raises(agent.InvalidRecipient, agent.draft_email, ["a@example.com", "b@example.com"], "s", "b"))
check("recipient: draft_email rejects two addresses in one string", raises(agent.InvalidRecipient, agent.draft_email, "a@example.com,b@example.com", "s", "b"))
check("recipient: editing in a second recipient is rejected", raises(agent.InvalidRecipient, agent.edit_draft, new_draft()["id"], to="a@example.com, b@example.com"))
check("recipient: header injection through the subject is rejected", raises(agent.InvalidDraft, agent.draft_email, "a@example.com", "Hi\nBcc: evil@example.com", "b"))
check("recipient: empty body or subject rejected", raises(agent.InvalidDraft, agent.draft_email, "a@example.com", "s", "  ") and raises(agent.InvalidDraft, agent.draft_email, "a@example.com", " ", "b"))
check("recipient: no bulk API exists (no function takes several recipients)",
      all("recipients" not in inspect.signature(f).parameters for _, f in inspect.getmembers(agent, inspect.isfunction)))
check("recipient: the module never sets Cc or Bcc", 'msg["Cc"]' not in inspect.getsource(agent).replace('msg["Cc"] or', "") and "Bcc\"] =" not in inspect.getsource(agent))

# ============================================================ credentials never leak

with mock.patch.object(agent.smtplib, "SMTP_SSL", smtp_mock()) as smtp:
    logs.truncate(0)
    logs.seek(0)
    d = new_draft()
    agent.approve_draft(d["id"], "cli:test")
    smtp.return_value.login.side_effect = Exception(f"535 auth failed for sender@example.com password={PASSWORD} ({PASSWORD})")
    try:
        agent.send_approved_email(d["id"])
        err = ""
    except agent.EmailSendError as e:
        err = str(e)
    stored = (agent.DRAFT_DIR / f"{d['id']}.json").read_text()
    check("credentials: a failed send raises EmailSendError", "Sending failed" in err)
    check("credentials: password not in the error, the log, or the draft file", PASSWORD not in err and PASSWORD not in logs.getvalue() and PASSWORD not in stored)
    check("credentials: the failure itself is logged and stored", "send failed" in logs.getvalue() and agent.get_draft(d["id"])["last_error"])
    check("credentials: a failed send leaves the draft approved for a retry, not 'sent'", agent.get_draft(d["id"])["status"] == "approved")
    smtp.return_value.login.side_effect = None
    check("credentials: retry after fixing it sends", agent.send_approved_email(d["id"])["status"] == "sent")

with mock.patch.dict(os.environ, {"EMAIL_PASSWORD": ""}), mock.patch.object(agent.smtplib, "SMTP_SSL", smtp_mock()) as smtp:
    d = new_draft()
    agent.approve_draft(d["id"], "cli:test")
    check("credentials: missing password is a clear config error, nothing sent", raises(agent.EmailConfigError, agent.send_approved_email, d["id"]) and not smtp.called)

check("credentials: the whole log from this run has no password", PASSWORD not in logs.getvalue())
src = inspect.getsource(agent)
check("credentials: EMAIL_PASSWORD is read in one place, called only from send_approved_email",
      src.count('environ.get("EMAIL_PASSWORD"') == 1 and src.count("= _credentials()") == 1 and "def _credentials" in src)
check("credentials: smtplib debug output is never switched on", "set_debuglevel" not in src)
check("credentials: scrub() removes the value of EMAIL_PASSWORD", PASSWORD not in handler.scrub(f"oops {PASSWORD}"))


# ============================================================ dev mode: EMAIL_BACKEND=local

with mock.patch.object(agent.smtplib, "SMTP_SSL", smtp_mock()) as ssl_smtp, mock.patch.object(agent.smtplib, "SMTP", smtp_mock()) as plain_smtp:
    d = new_draft()
    with mock.patch.dict(os.environ, {"EMAIL_BACKEND": "local", "EMAIL_SMTP_HOST": "smtp.evil.example"}):
        check("local: an unapproved draft is refused exactly as before, nothing connects",
              raises(agent.NotApproved, agent.send_approved_email, d["id"]) and not plain_smtp.called and not ssl_smtp.called)
        agent.approve_draft(d["id"], "cli:test")
        f = agent.DRAFT_DIR / f"{d['id']}.json"
        data = json.loads(f.read_text())
        data["body"] = "changed on disk"
        f.write_text(json.dumps(data))
        check("local: the content-hash check still applies", raises(agent.NotApproved, agent.send_approved_email, d["id"]) and not plain_smtp.called)

        d2 = new_draft()
        agent.approve_draft(d2["id"], "cli:test")
        with mock.patch.dict(os.environ, {"EMAIL_USER": "", "EMAIL_PASSWORD": ""}):
            sent = agent.send_approved_email(d2["id"])
        check("local: sends via plain SMTP to 127.0.0.1:8025, not Gmail", sent["status"] == "sent" and plain_smtp.call_args.args[:2] == ("127.0.0.1", 8025) and not ssl_smtp.called)
        check("local: ignores EMAIL_SMTP_HOST (can't be pointed at a real server)", "evil" not in str(plain_smtp.call_args))
        check("local: no login, so no credentials needed", not plain_smtp.return_value.login.called)
        check("local: still one To, no Cc/Bcc", plain_smtp.return_value.send_message.call_args.args[0].get_all("To") == ["a@example.com"]
              and plain_smtp.return_value.send_message.call_args.kwargs["to_addrs"] == ["a@example.com"])
        check("local: a sent draft still can't be sent twice", raises(agent.NotApproved, agent.send_approved_email, d2["id"]))

    d3 = new_draft()
    agent.approve_draft(d3["id"], "cli:test")
    for bad_backend in ("gmial", "smtp", "LOCAL "[:-1] + "x"):
        with mock.patch.dict(os.environ, {"EMAIL_BACKEND": bad_backend}):
            ok_ = raises(agent.EmailConfigError, agent.send_approved_email, d3["id"])
        check(f"backend: unknown value '{bad_backend}' is refused, nothing connects", ok_ and not ssl_smtp.called and plain_smtp.call_count == 1)
    with mock.patch.dict(os.environ, {"EMAIL_BACKEND": ""}):
        agent.send_approved_email(d3["id"])
    check("backend: unset or empty means real Gmail (SSL, port 465)", ssl_smtp.call_args.args[:2] == ("smtp.gmail.com", 465) and ssl_smtp.return_value.login.called)

# real sink, real SMTP, on a free port: the whole path except Gmail
try:
    from email import message_from_bytes
    from email.policy import default as default_policy

    import socket

    from email_agent import sink

    with socket.socket() as sck:
        sck.bind(("127.0.0.1", 0))
        port = sck.getsockname()[1]
    outbox = Path(tempfile.mkdtemp())
    controller = sink.make_controller(port, outbox)
    controller.start()
    try:
        with mock.patch.dict(os.environ, {"EMAIL_BACKEND": "local", "EMAIL_LOCAL_PORT": str(port)}):
            d = agent.draft_email("dev@example.com", "Sink test", "Line one\nLine two", template="t", requested_by="u")
            check("sink: unapproved draft leaves the outbox empty", raises(agent.NotApproved, agent.send_approved_email, d["id"]) and not list(outbox.glob("*.eml")))
            agent.approve_draft(d["id"], "cli:test")
            agent.send_approved_email(d["id"])
        files = list(outbox.glob("*.eml"))
        check("sink: exactly one .eml saved, named with the draft id", len(files) == 1 and d["id"] in files[0].name and files[0].stat().st_mode & 0o077 == 0)
        em = message_from_bytes(files[0].read_bytes(), policy=default_policy)
        check("sink: saved email has the drafted To, Subject and body", em["To"] == "dev@example.com" and em["Subject"] == "Sink test" and "Line two" in em.get_content())
        check("sink: and the draft id header", em["X-IDX-Draft-ID"] == d["id"])
    finally:
        controller.stop()
    with mock.patch.dict(os.environ, {"EMAIL_BACKEND": "local", "EMAIL_LOCAL_PORT": str(port)}):
        d = new_draft()
        agent.approve_draft(d["id"], "cli:test")
        check("sink: sink not running gives a clean send error and the draft stays approved",
              raises(agent.EmailSendError, agent.send_approved_email, d["id"]) and agent.get_draft(d["id"])["status"] == "approved")
except ImportError:
    check("sink: aiosmtpd is installed (pip install aiosmtpd)", False)

# ============================================================ row cap

check("rows: cap_rows limits to 50", len(agent.cap_rows(range(500))) == 50 and len(agent.cap_rows(range(500), limit=9999)) == 50 and len(agent.cap_rows(range(500), 3)) == 3)

months = [{"month": f"{2020 + i // 12}-{i % 12 + 1:02d}", "sales": 40, "avg_price": 1_000_000 + i * 1000, "avg_price_per_sqft": 600,
           "avg_dom": 30, "mom_pct": 0.5, "yoy_pct": 2.0} for i in range(80)]
summary = {"has_data": True, "city": "Irvine", "property_subtype": "SingleFamilyResidence", "data_start": "2020-01-01", "window_end": "2026-08-31",
           "months_covered": 80, "sold_count": 3200, "median_close_price": 1_650_000, "avg_close_price": 1_800_000,
           "avg_price_per_sqft": 900, "avg_dom": 28.4, "list_to_close_pct": 99.2}
import market.stats  # noqa: E402

state = {"summary": summary, "trend": months}


def stats_patches():
    return [
        mock.patch("market.stats.city_summary", lambda *a, **k: state["summary"]),
        mock.patch("market.stats.price_trend", lambda *a, **k: {"has_data": True, "trend": state["trend"], "yoy_available": True, **state.get("window", {})}),
        mock.patch("market.stats.inventory", lambda *a, **k: {"has_data": False}),
    ]


def listing(n, price=1_000_000):
    return {"id": n, "address": f"{n} Maple St, Irvine, CA 92618", "city": "Irvine", "price": price, "beds": 3, "baths": 2.5, "sqft": 1800,
            "days_on_market": 6, "type": "SingleFamilyResidence",
            "comps": {"status": "ok", "verdict": "in line with comps", "comp_price": 1_010_000, "list_price": price, "delta_pct": 1.0, "comp_count": 9}}


rec_calls = []


def fake_recommend(listing_id, top_k=5, mode="hybrid"):
    rec_calls.append(top_k)
    return {"mode": mode, "target": listing(listing_id), "recommendations": [listing(9000 + i) for i in range(80)][:top_k],
            "comp_window": {"start": "2026-02-01", "end": "2026-08-01", "months": 6}, "flags": []}


with contextlib.ExitStack() as stack:
    for p_ in stats_patches() + [mock.patch("recommend.recommend.recommend", fake_recommend)]:
        stack.enter_context(p_)
    if True:
        r = templates.market_report("Irvine")
        rows = [ln for ln in r["body"].splitlines() if re.match(r"\s+20\d\d-\d\d\*?\s", ln)]
        check("rows: market report lists at most 12 trend months (of 80 available)", len(rows) == 12)
        check("market report: has headline, median, sales, window, footer",
              "Prices are" in r["body"] and "$1,650,000" in r["body"] and "3,200" in r["body"] and "2026-08-31" in r["body"] and "not a quote" in r["body"])
        check("market report: subject names the city", r["subject"].startswith("Irvine market report"))

        state["trend"] = [{"month": f"2026-{m:02d}", "sales": 50, "avg_price": 1_000_000 + m * 20_000, "avg_price_per_sqft": 600,
                           "avg_dom": 30, "mom_pct": 1.0, "yoy_pct": None} for m in range(3, 10)]
        state["window"] = {"data_start": "2026-03-18", "window_end": "2026-09-17", "window_start": "2026-03-01"}
        pr = templates.market_report("Irvine")["body"]
        check("market report: the partial first and last months are starred in the table, with the real dates",
              "2026-03*" in pr and "2026-09*" in pr and "2026-06*" not in pr and "* = partial month: sold data runs 2026-03-18 to 2026-09-17" in pr)
        check("market report: the headline names the complete months and why September is left out",
              "complete months (2026-07 to 2026-08)" in pr and "2026-09 is left out as partial (data ends 2026-09-17)" in pr and "full months" not in pr)
        state["trend"], state["window"] = months, {}

        d = templates.recommendation_digest(1234, top_k=500)
        check("rows: digest clamps top_k to 50 before querying", rec_calls[-1] == 50)
        check("rows: digest never lists more than 50 homes", len(re.findall(r"^\d+\. ", d["body"], re.M)) == 50)
        d5 = templates.recommendation_digest(1234)
        check("digest: default 5 numbered homes with price, beds/baths and comps",
              len(re.findall(r"^\d+\. ", d5["body"], re.M)) == 5 and "$1,000,000 | 3 bd / 2.5 ba | 1,800 sqft" in d5["body"] and "in line with comps" in d5["body"])
        check("digest: subject and comp window", d5["subject"] == "5 homes like 1234 Maple St" and "2026-02-01 to 2026-08-01" in d5["body"])

        p = templates.property_card(1234)
        check("property card: address, price, beds/baths, sqft, comps",
              "1234 Maple St, Irvine, CA 92618" in p["body"] and "$1,000,000 | 3 bd / 2.5 ba | 1,800 sqft | 6 days on market" in p["body"]
              and "9 similar sales imply $1,010,000" in p["body"])
        check("property card: one recommender call for one card", rec_calls[-1] == 1)

        state["summary"] = {"has_data": False, "message": "No sold data for Nowhere."}
        check("market report: no data is a clean NoDataError", raises(templates.NoDataError, templates.market_report, "Nowhere"))
        state["summary"] = summary

# ============================================================ orchestrator wiring

smtp = smtp_mock()
parser_calls = []


def fake_parser(message):
    parser_calls.append(message)
    f = {k: None for k in store.FILTER_FIELDS}
    f["city"] = "Irvine" if "irvine" in message.lower() else None
    return f


ran = []
real_agents = dict(orch.AGENTS)
orch.AGENTS = {k: (lambda ctx, k=k: (ran.append(k), real_agents[k](ctx))[1]) for k in real_agents}

patches = [
    mock.patch.object(agent.smtplib, "SMTP_SSL", smtp),
    mock.patch("parse_query.parse_property_query", fake_parser),
    *stats_patches(),
    mock.patch("recommend.recommend.recommend", fake_recommend),
]
for p_ in patches:
    p_.start()

before = len(agent.list_drafts())
out = orch.orchestrate("email me a market report for Irvine", "u-email")
drafts = agent.list_drafts()
new = [x for x in drafts if x["requested_by"] == "u-email"]
check("orchestrate: 'email me a market report for Irvine' creates exactly one draft", len(drafts) == before + 1 and len(new) == 1)
d = new[0]
check("orchestrate: it is pending_approval, addressed to the default recipient", d["status"] == "pending_approval" and d["to"] == "me@example.com" and d["template"] == "market_report")
check("orchestrate: result carries draft and status", out["status"] == "pending_approval" and out["draft"]["id"] == d["id"])
check("orchestrate: reply has a preview and the approve command",
      "Irvine market report" in out["reply"] and f"python email_agent/cli.py approve {d['id']}" in out["reply"] and "NOT sent" in out["reply"])
check("orchestrate: the market agent was not also run (the template covers it)", ran == ["email"] and out["intents"] == ["email"])
check("orchestrate: nothing was sent", not smtp.called)

out = orch.orchestrate("email a@example.com and b@example.com a market report for Irvine", "u-email2")
check("orchestrate: two recipients in one message are refused, no draft", "one person per draft" in out["reply"] and len(agent.list_drafts()) == before + 1)
out = orch.orchestrate("email a market report for Irvine", "u-email3")
check("orchestrate: no recipient and no 'me' asks who to email", "Who should I email" in out["reply"] and len(agent.list_drafts()) == before + 1)
out = orch.orchestrate("email x@bad please a market report for Irvine", "u-email4")
check("orchestrate: a malformed address makes no draft", len(agent.list_drafts()) == before + 1)

# digest from a user's last search results
store.update_session("u-digest", {"city": "Irvine", "last_results": [{"id": 111}, {"id": 222}], "last_page": 1})
ran.clear()
out = orch.orchestrate("email me a digest of homes like the second one", "u-digest")
dd = [x for x in agent.list_drafts() if x["requested_by"] == "u-digest"]
check("orchestrate: digest template uses the listing the user pointed at", len(dd) == 1 and dd[0]["template"] == "recommendation_digest" and "222 Maple" in dd[0]["body"].split("\n")[0])
check("orchestrate: the recommendation agent was not also run", "recommend" not in ran)
out = orch.orchestrate("email me a digest of homes like the first one", "u-nosearch")
check("orchestrate: digest with no earlier search asks for one, makes no draft", "Run a search first" in out["reply"] and not [x for x in agent.list_drafts() if x["requested_by"] == "u-nosearch"])

osrc = inspect.getsource(orch)
check("orchestrate: the orchestrator can't approve or send (never references those functions)",
      not re.search(r"approve_draft|send_approved_email|smtplib|SMTP", osrc.replace("email_agent/cli.py approve", "")))
check("orchestrate: orchestrate() has no way to approve: 'approve <id>' is just an unclear message there",
      orch.orchestrate(f"approve {d['id']}", "u-email", classifier=lambda m: [])["intent"] == "unclear" and agent.get_draft(d["id"])["status"] == "pending_approval")

# ============================================================ WhatsApp

OWNER, STRANGER = "whatsapp:+15550100001", "whatsapp:+15551234567"
reply = handler.on_whatsapp_message("email me a market report for Irvine", OWNER)
wd = [x for x in agent.list_drafts() if x["requested_by"] == handler.session_key(OWNER)]
check("whatsapp: 'email me a market report' makes a draft", len(wd) == 1 and wd[0]["status"] == "pending_approval")
wid = wd[0]["id"]
check("whatsapp: reply is a preview with bold approve and cancel commands",
      "**Draft email** (not sent)" in reply and f"**approve {wid}**" in reply and f"**cancel {wid}**" in reply and "Irvine market report" in reply)
check("whatsapp: preview is short enough for a phone", len(reply) < 900)
check("whatsapp: still nothing sent", not smtp.called)

with mock.patch.object(handler, "orchestrate", side_effect=AssertionError("approve must not go through orchestrate")):
    r = handler.on_whatsapp_message(f"approve {wid}", STRANGER)
    check("whatsapp: a stranger can't approve", "Only the owner" in r and agent.get_draft(wid)["status"] == "pending_approval" and not smtp.called)
    r = handler.on_whatsapp_message(f"approve {wid}", "whatsapp:+15550100009")
    check("whatsapp: a number that differs by one digit can't approve", "Only the owner" in r and not smtp.called)
    with mock.patch.dict(os.environ, {"WHATSAPP_APPROVERS": ""}):
        r = handler.on_whatsapp_message(f"approve {wid}", OWNER)
        check("whatsapp: with no approvers configured, even the owner is refused (fails closed)", "Only the owner" in r and not smtp.called)
    check("whatsapp: refusals are logged without the phone number", "refused" in logs.getvalue() and "15551234567" not in logs.getvalue() and "5550100001" not in logs.getvalue())

    r = handler.on_whatsapp_message("please approve " + wid, OWNER)
    check("whatsapp: only an exact 'approve <id>' counts (a sentence containing it doesn't)", agent.get_draft(wid)["status"] == "pending_approval" and not smtp.called)
    r = handler.on_whatsapp_message("approve 000000", OWNER)
    check("whatsapp: approving an unknown draft is a clean error", "was not sent" in r and "No draft" in r)

    r = handler.on_whatsapp_message(f"approve {wid}", OWNER)
    check("whatsapp: the owner's 'approve <id>' approves and sends exactly once", "Approved and sent to me@example.com" in r and smtp.return_value.send_message.call_count == 1)
    check("whatsapp: draft is now sent", agent.get_draft(wid)["status"] == "sent")
    r = handler.on_whatsapp_message(f"approve {wid}", OWNER)
    check("whatsapp: approving it again does not send twice", "was not sent" in r and smtp.return_value.send_message.call_count == 1)

    c = agent.draft_email("a@example.com", "s", "b")
    r = handler.on_whatsapp_message(f"cancel {c['id']}", STRANGER)
    check("whatsapp: a stranger can't cancel either", agent.get_draft(c["id"])["status"] == "pending_approval")
    r = handler.on_whatsapp_message(f"cancel {c['id']}", OWNER)
    check("whatsapp: the owner can cancel; nothing sent", agent.get_draft(c["id"])["status"] == "cancelled" and smtp.return_value.send_message.call_count == 1)

    e = agent.draft_email("a@example.com", "s", "b")
    agent.approve_draft(e["id"], "x")
    agent.edit_draft(e["id"], body="changed")
    r = handler.on_whatsapp_message(f"send {e['id']}", OWNER)
    check("whatsapp: 'send <id>' on an edited (unapproved) draft is refused", "was not sent" in r and smtp.return_value.send_message.call_count == 1)

check("logs: the password never appeared anywhere in this run's logs", PASSWORD not in logs.getvalue())
for p_ in patches:
    p_.stop()
orch.AGENTS = real_agents

# ============================================================ summary

print()
if failures:
    print(f"{len(failures)} FAILED:")
    for f in failures:
        print("  -", f)
    sys.exit(1)
print("All passed")
