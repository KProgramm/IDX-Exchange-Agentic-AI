"""
Week 10: WhatsApp layer. One entry point, on_whatsapp_message(message, user_id) -> reply text.

    WhatsApp -> OpenClaw -> on_whatsapp_message() -> orchestrate() -> format_for_whatsapp() -> reply

Nothing here talks to WhatsApp. Whatever delivers the message (plugin, hook, webhook) calls this function and
sends back the string it returns.

- Sessions: the WhatsApp user id is hashed into the session key, so every user gets their own file under
  .sessions/ (two ids can never collide, and phone numbers don't end up in file names). "show me more" and
  "homes like the first one" work because orchestrate() reads and writes that session.
- Errors: any failure becomes "Sorry, I hit an issue. Please try again." The error is logged with secrets
  and the user's id removed.
- Formatting: plain text; bold is written **like this** because OpenClaw converts markdown (a single *x* would come out italic), at most 5 listings per reply, numbered so
  "the first one" is unambiguous.

CLI (one message, prints the reply; handy for a hook or a webhook that shells out):
    python whatsapp/handler.py --user 15551234567 "3 bed homes in Irvine under 1.5M"
"""

import argparse
import hashlib
import logging
import os
import re
import sys
import threading
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # first, so `orchestrator` and `whatsapp` are our packages even when run as a script

from orchestrator.orchestrator import _trend_headline, orchestrate  # noqa: E402
from common.redact import scrub  # noqa: E402,F401  (re-exported: tests and server import it from here)
from search.search_listings import money  # noqa: E402

log = logging.getLogger("whatsapp")

ERROR_REPLY = "Sorry, I hit an issue. Please try again."
EMPTY_REPLY = "Send me a question, like \"3 bed homes in Irvine under $1.5M\"."
MAX_LISTINGS = 5
MAX_SECTION_CHARS = 700   # a knowledge answer or email draft longer than this is cut
MAX_REPLY_CHARS = 1800    # about two phone screens; WhatsApp itself allows 4096


# ---------------------------------------------------------------- safe logging

def session_key(user_id):
    """The id orchestrate() sees. A hash, so distinct WhatsApp ids always get distinct session files."""
    return "wa_" + hashlib.sha256(str(user_id).encode()).hexdigest()[:20]


def _log_error(user_id, where, exc=None, detail=None):
    who = session_key(user_id)[3:11]  # short hash, never the phone number
    body = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)) if exc else str(detail)
    log.error("[whatsapp] user=%s %s: %s", who, where, scrub(body).strip())


# ---------------------------------------------------------------- formatting

def _clean(value):
    return str(value).replace("*", "").strip()


def bold(text):
    """OpenClaw converts markdown before sending: **x** becomes WhatsApp bold, but *x* becomes italics."""
    return f"**{text}**"


def _num(value, digits=0):
    """'3', 2.0, Decimal('2.5') -> '3', '2', '2.5'. None or junk -> None."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f"{f:,.{digits}f}" if f == int(f) or digits else f"{f:g}"


def _card(address, city, price, beds, baths, sqft, dom, n=None):
    """One listing, two lines: bold 'address, city', then price, beds/baths, sqft and days on market."""
    title = ", ".join(_clean(p) for p in (address, city) if p) or "Address n/a"
    facts = [money(price) if price is not None else "price n/a"]
    b, ba = _num(beds), _num(baths)
    facts.append(f"{b if b is not None else '?'} bd / {ba if ba is not None else '?'} ba")
    s = _num(sqft)
    facts.append(f"{int(float(s.replace(',', ''))):,} sqft" if s else "sqft n/a")
    d = _num(dom)
    facts.append(f"{d} day{'' if d == '1' else 's'} on market" if d is not None else "days on market n/a")
    return (f"{n}. " if n else "") + f"{bold(title)}\n" + " | ".join(facts)


def _from_row(row, n):
    return _card(row.get("L_Address"), row.get("L_City"), row.get("L_SystemPrice"), row.get("L_Keyword2"),
                 row.get("LM_Dec_3"), row.get("LM_Int2_3"), row.get("DaysOnMarket"), n)


def _street(address):
    """'595 N Garfield Avenue 7, Pasadena, CA 91101' -> '595 N Garfield Avenue 7' (city is shown separately)."""
    return str(address).split(",")[0]


def _from_rec(rec, n):
    return _card(_street(rec["address"]), rec.get("city"), rec.get("price"), rec.get("beds"), rec.get("baths"),
                 rec.get("sqft"), rec.get("days_on_market"), n)


def _short(text, limit=MAX_SECTION_CHARS):
    """Cut at the last line or sentence end before `limit`, then add an ellipsis."""
    text = text.strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = max(cut.rfind("\n"), cut.rfind(". "), cut.rfind("? "))
    return (cut[:end + 1] if end > limit // 2 else cut.rstrip()) + " …"


def _search_section(r):
    data = r.get("data") or {}
    rows = data.get("listings")
    if not rows:  # a question ("which city?"), "no results", "that's all", or a reset: the agent's own text is right
        return _short(r["text"])
    shown = rows[:MAX_LISTINGS]
    city = _clean(rows[0].get("L_City") or "your search")
    page = data.get("page", 1)
    if data.get("semantic"):  # a description search: ranked by meaning, not a filter list
        where = _clean((data.get("filters") or {}).get("city") or "California")
        head = bold(f"Best matches in {where}" + (f", page {page}" if page > 1 else ""))
    else:
        head = bold(f"{city} homes, page {page}")
    if data.get("filters_note"):  # a description search still honours the filters from earlier turns: say which
        head += f"\nUsing your filters: {data['filters_note']}. Say \"reset\" to start over."
    if r["text"].startswith("No budget given"):  # keep the "affordable" assumption visible
        head += "\n" + _short(r["text"].split("\n", 1)[0], 160)
    cards = "\n\n".join(_from_row(row, i) for i, row in enumerate(shown, 1))
    tip = "\nTip: add a city to narrow this down." if data.get("semantic") and not (data.get("filters") or {}).get("city") else ""
    return f"{head}\n\n{cards}\n\nReply \"more\" for the next page, or \"homes like the first one\".{tip}"


def _market_section(r):
    data = r.get("data") or {}
    s, t = data.get("summary"), data.get("trend")
    if not s or not t or not s.get("has_data", True) or not t.get("has_data", True):
        return _short(r["text"])
    from market.cli import format_inventory

    lines = [
        f"{bold(s['city'] + ' market')} ({s['property_subtype']})",
        f"Median sold {money(s['median_close_price'])} | avg {money(s['avg_close_price'])}",
        f"{s['sold_count']:,} sales | avg {s['avg_dom']:.0f} days on market" if s.get("avg_dom") is not None
        else f"{s['sold_count']:,} sales",
        _trend_headline(t),
    ]
    if data.get("inventory"):
        lines += ["", *[ln.strip() for ln in format_inventory(data["inventory"]).splitlines()[:4]]]
    lines.append(f"_Sold data through {s['window_end']}._")
    return "\n".join(lines)


def _recommend_section(r):
    data = r.get("data")
    if not isinstance(data, dict) or not data.get("recommendations"):
        return _short(r["text"])
    t = data["target"]
    lines = [bold(f"Homes like {_clean(_street(t['address']))}"), ""]
    for i, rec in enumerate(data["recommendations"][:MAX_LISTINGS], 1):
        card = _from_rec(rec, i)
        c = rec.get("comps") or {}
        if c.get("status") == "ok":
            card += f"\nSold comps: {c['verdict']} ({c['delta_pct']:+.0f}%)"
        lines.append(card + "\n")
    return "\n".join(lines).strip()


def _email_section(r):
    data = r.get("data")
    d = data.get("draft") if isinstance(data, dict) else None
    if not d:  # a question ("who should I email?") or a refusal
        return _short(r["text"])
    body = _short(d["body"], 420)
    return (f"{bold('Draft email')} (not sent)\nTo: {d['to']}\nSubject: {d['subject']}\n\n{body}\n\n"
            f"Reply {bold('approve ' + d['id'])} to send it, or {bold('cancel ' + d['id'])} to discard it.")


def _plain_section(r):
    return _short(r["text"])


SECTIONS = {
    "propertySearch": _search_section, "semanticSearch": _search_section, "marketStats": _market_section,
    "recommendation": _recommend_section, "rag": _plain_section, "emailDraft": _email_section,
}
FRIENDLY = {
    "propertySearch": "the listing search", "semanticSearch": "the description search", "marketStats": "the market stats", "recommendation": "similar homes",
    "rag": "that answer", "emailDraft": "the email draft",
}


def format_for_whatsapp(result):
    """
    orchestrate() result -> one WhatsApp-ready string. Listings are capped at 5, one bold 'address, city' per
    listing, then price, beds/baths, sqft and days on market. Mixed replies are separate blocks with no headers.
    A failed agent is mentioned in a line; if every agent failed, the generic error reply is returned.
    """
    results = result.get("results") or {}
    if not results:  # unclear intent: the orchestrator's own "could you rephrase" text
        return _short(result.get("reply") or ERROR_REPLY, MAX_REPLY_CHARS)

    blocks, failed = [], []
    for name, r in results.items():
        if not r.get("ok"):
            failed.append(name)
            continue
        try:
            blocks.append(SECTIONS.get(name, _plain_section)(r))
        except Exception as e:  # a surprise in one agent's data must not lose the other sections
            _log_error("formatter", f"format {name}", e)
            blocks.append(_short(r.get("text", "")))
    if not blocks:
        return ERROR_REPLY
    if failed:
        blocks.append("(Couldn't get " + " or ".join(FRIENDLY.get(n, n) for n in failed) + " this time.)")
    return _short("\n\n".join(blocks), MAX_REPLY_CHARS)


# ---------------------------------------------------------------- entry point

_locks, _locks_guard = {}, threading.Lock()


def _user_lock(key):
    with _locks_guard:
        return _locks.setdefault(key, threading.Lock())


# ---------------------------------------------------------------- email approval

EMAIL_COMMAND = re.compile(r"^\s*(approve|send|cancel)\s+([0-9a-f]{6})\s*[.!]?\s*$", re.I)


def is_approver(user_id):
    """True only for numbers listed in WHATSAPP_APPROVERS (.env). Unset or empty means nobody: it fails closed."""
    allowed = {re.sub(r"\D", "", n) for n in os.environ.get("WHATSAPP_APPROVERS", "").split(",")} - {""}
    return re.sub(r"\D", "", str(user_id)) in allowed


def _email_command(action, draft_id, user_id):
    """"approve <id>" / "send <id>" / "cancel <id>". Only an allowlisted number can use them."""
    from email_agent import agent as mail

    if not is_approver(user_id):
        _log_error(user_id, "email command refused", detail=f"{action} {draft_id} from a number that isn't an approver")
        return "Only the owner can approve or cancel emails."
    try:
        if action == "cancel":
            mail.cancel_draft(draft_id)
            return f"Draft {draft_id} cancelled. Nothing was sent."
        if action == "approve":  # approve, then send: this message is the explicit approval of the draft shown
            mail.approve_draft(draft_id, approved_by="whatsapp:" + session_key(user_id)[3:11])
        sent = mail.send_approved_email(draft_id)
        return f"Approved and sent to {sent['to']}.\nSubject: {sent['subject']}" if action == "approve" else f"Sent to {sent['to']}."
    except mail.EmailError as e:
        return f"Draft {draft_id} was not sent. {e}"


def on_whatsapp_message(message, user_id):
    """Handle one incoming WhatsApp text. Always returns a string to send back; never raises."""
    if not isinstance(message, str) or not message.strip():
        return EMPTY_REPLY
    key = session_key(user_id)
    try:
        cmd = EMAIL_COMMAND.match(message)
        if cmd:  # handled here, not by orchestrate(): only this layer knows the real WhatsApp number
            with _user_lock(key):
                return _email_command(cmd.group(1).lower(), cmd.group(2).lower(), user_id)
        with _user_lock(key):  # two quick messages from one user are handled in order, not interleaved
            result = orchestrate(message.strip(), key)
        for r in (result.get("results") or {}).values():
            if not r.get("ok"):
                _log_error(user_id, f"{r.get('agent')} failed", detail=r.get("error"))
        return format_for_whatsapp(result)
    except Exception as e:
        _log_error(user_id, "handler", e)
        return ERROR_REPLY


def main():
    ap = argparse.ArgumentParser(description="Handle one WhatsApp message and print the reply.")
    ap.add_argument("message")
    ap.add_argument("--user", required=True, help="WhatsApp user id (selects the session)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    print(on_whatsapp_message(args.message, args.user))


if __name__ == "__main__":
    main()
