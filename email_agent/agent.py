"""
Week 11: email agent with approval guardrails. Replaces the Week 9 emailDraft stub.

(The folder is email_agent/, not email/: a top-level package named `email` would shadow Python's own `email`
module, which smtplib imports.)

Lifecycle of a draft, stored as one JSON file per draft in .email_drafts/:

    draft_email()        -> status "pending_approval"            nothing is sent
    approve_draft()      -> status "approved"                    a separate, explicit step (email_agent/cli.py
                                                                  approve <id>, or "approve <id>" from the owner
                                                                  on WhatsApp). Records a hash of the exact
                                                                  recipient + subject + body that was approved.
    send_approved_email  -> status "sent"                        only if the draft is "approved" AND its current
                                                                  content still matches the approved hash.
    edit_draft()         -> back to "pending_approval"           an edit invalidates the approval.
    cancel_draft()       -> status "cancelled"                   can never be approved or sent.

Guardrails (each has a test in tests/test_email.py):
    - no send without approval; a sent draft can't be sent twice
    - the approval is tied to the exact content: editing the draft, or changing the file on disk, voids it
    - exactly one recipient per draft, strictly validated (no lists, display names or header injection)
    - at most MAX_ROWS (50) rows from any query go into an email (see templates.py)
    - dev mode: EMAIL_BACKEND=local sends to the sink on 127.0.0.1 (email_agent/sink.py) instead of Gmail, after
      exactly the same approval checks. Unset means Gmail; any other value is refused.
    - credentials (EMAIL_USER / EMAIL_PASSWORD from .env) are read only inside send_approved_email, and
      nothing that is logged, stored in a draft or returned in an error contains them
    - the orchestrator can only call draft_email(); it never imports approve or send
"""

import json
import logging
import os
import re
import secrets
import smtplib
import ssl
import time
from datetime import datetime, timezone
from email.message import EmailMessage
from email.utils import parseaddr
from hashlib import sha256
from pathlib import Path

from dotenv import load_dotenv

from common.redact import scrub

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DRAFT_DIR = ROOT / ".email_drafts"
MAX_ROWS = 50          # most rows of any query that may go into one email
MAX_BODY_CHARS = 20_000
MAX_SUBJECT_CHARS = 200
SMTP_TIMEOUT = 30
LOCAL_HOST, LOCAL_PORT = "127.0.0.1", 8025   # the dev sink (email_agent/sink.py)
LOCAL_SENDER = "idx-dev@localhost"

PENDING, APPROVED, SENT, CANCELLED = "pending_approval", "approved", "sent", "cancelled"
ID_RE = re.compile(r"^[0-9a-f]{6}$")

log = logging.getLogger("email_agent")


class EmailError(Exception):
    """Base class. Messages are safe to show to a user and never contain credentials."""


class InvalidRecipient(EmailError):
    pass


class InvalidDraft(EmailError):
    pass


class NotApproved(EmailError):
    pass


class EmailConfigError(EmailError):
    pass


class EmailSendError(EmailError):
    pass


# ---------------------------------------------------------------- validation

_LOCAL = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]{1,64}$")
_LABEL = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")


def validate_recipient(value):
    """
    Return the address lower-cased, or raise InvalidRecipient. Accepts exactly one bare address: no lists
    (comma, semicolon or space separated), no "Name <a@b.com>", no control characters or newlines (which would
    let a recipient smuggle in extra headers like Bcc).
    """
    if not isinstance(value, str):
        raise InvalidRecipient("Give exactly one email address, as text. Lists are not allowed.")
    addr = value.strip()
    if not addr:
        raise InvalidRecipient("The recipient is empty.")
    if len(addr) > 254:
        raise InvalidRecipient("That email address is too long.")
    if any(c in addr for c in ",;<>\"'()[]\\ \t\r\n") or any(ord(c) < 32 or ord(c) == 127 for c in addr):
        raise InvalidRecipient("One plain email address only (no lists, names or spaces).")
    if addr.count("@") != 1:
        raise InvalidRecipient("That doesn't look like an email address.")
    local, domain = addr.split("@")
    labels = domain.split(".")
    if (not _LOCAL.match(local) or local.startswith(".") or local.endswith(".") or ".." in local
            or len(labels) < 2 or not all(_LABEL.match(p) for p in labels) or not re.fullmatch(r"[A-Za-z]{2,}", labels[-1])):
        raise InvalidRecipient("That doesn't look like a valid email address.")
    if parseaddr(addr)[1] != addr:
        raise InvalidRecipient("That doesn't look like a valid email address.")
    return addr.lower()


def _validate_content(subject, body):
    if not isinstance(subject, str) or not subject.strip():
        raise InvalidDraft("The subject is empty.")
    if re.search(r"[\r\n\x00]", subject):
        raise InvalidDraft("The subject can't contain line breaks.")
    if len(subject) > MAX_SUBJECT_CHARS:
        raise InvalidDraft(f"The subject is over {MAX_SUBJECT_CHARS} characters.")
    if not isinstance(body, str) or not body.strip():
        raise InvalidDraft("The body is empty.")
    if len(body) > MAX_BODY_CHARS:
        raise InvalidDraft(f"The body is over {MAX_BODY_CHARS} characters.")
    return subject.strip(), body.strip()


def cap_rows(rows, limit=MAX_ROWS):
    """At most `limit` (never more than MAX_ROWS) rows. Every query result that goes into an email passes here."""
    return list(rows)[: max(0, min(int(limit), MAX_ROWS))]


# ---------------------------------------------------------------- storage

def _path(draft_id):
    if not isinstance(draft_id, str) or not ID_RE.match(draft_id):  # also blocks "../x": the id is never a path
        raise InvalidDraft("That isn't a draft id (6 characters, 0-9 and a-f).")
    return DRAFT_DIR / f"{draft_id}.json"


def _fingerprint(draft):
    """Hash of everything a human approves: who gets it, and exactly what it says."""
    payload = json.dumps([draft["to"], draft["subject"], draft["body"]], ensure_ascii=False)
    return sha256(payload.encode()).hexdigest()


def _save(draft):
    DRAFT_DIR.mkdir(exist_ok=True, mode=0o700)
    tmp = _path(draft["id"]).with_suffix(".tmp")
    tmp.write_text(json.dumps(draft, indent=2, ensure_ascii=False))
    os.chmod(tmp, 0o600)
    os.replace(tmp, _path(draft["id"]))


def get_draft(draft_id):
    try:
        return json.loads(_path(draft_id).read_text())
    except FileNotFoundError:
        raise InvalidDraft(f"No draft with id {draft_id}.") from None


def list_drafts(status=None):
    DRAFT_DIR.mkdir(exist_ok=True, mode=0o700)
    drafts = [json.loads(p.read_text()) for p in sorted(DRAFT_DIR.glob("*.json"))]
    return [d for d in drafts if status is None or d["status"] == status]


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _event(draft, what):
    # Logs carry the draft id and the event only: no recipient, subject, body or credentials.
    log.info("[email] draft %s: %s", draft["id"], what)


# ---------------------------------------------------------------- lifecycle

def draft_email(to, subject, body, template=None, requested_by=None):
    """Save a draft with status "pending_approval" and return it. Never sends."""
    to = validate_recipient(to)
    subject, body = _validate_content(subject, body)
    for _ in range(20):
        draft_id = secrets.token_hex(3)
        if not _path(draft_id).exists():
            break
    else:
        raise EmailError("Couldn't allocate a draft id.")
    draft = {
        "id": draft_id, "status": PENDING, "to": to, "subject": subject, "body": body, "template": template,
        "requested_by": requested_by, "created_at": _now(), "approved_at": None, "approved_by": None,
        "approved_fingerprint": None, "sent_at": None, "last_error": None,
    }
    _save(draft)
    _event(draft, "created, pending approval")
    return draft


def edit_draft(draft_id, to=None, subject=None, body=None):
    """Change a draft. Whatever its status was, it goes back to "pending_approval" and any approval is voided."""
    draft = get_draft(draft_id)
    if draft["status"] in (SENT, CANCELLED):
        raise InvalidDraft(f"Draft {draft_id} is {draft['status']} and can't be edited. Make a new draft.")
    new_to = validate_recipient(to) if to is not None else draft["to"]
    new_subject, new_body = _validate_content(draft["subject"] if subject is None else subject,
                                              draft["body"] if body is None else body)
    draft.update(to=new_to, subject=new_subject, body=new_body, status=PENDING, approved_at=None,
                 approved_by=None, approved_fingerprint=None, last_error=None)
    _save(draft)
    _event(draft, "edited, approval cleared")
    return draft


def approve_draft(draft_id, approved_by):
    """Mark this exact draft approved. Separate from sending: it only records the decision."""
    if not approved_by:
        raise InvalidDraft("Say who is approving.")
    draft = get_draft(draft_id)
    if draft["status"] != PENDING:
        raise InvalidDraft(f"Draft {draft_id} is {draft['status']}; only a pending draft can be approved.")
    draft.update(status=APPROVED, approved_at=_now(), approved_by=str(approved_by),
                 approved_fingerprint=_fingerprint(draft))
    _save(draft)
    _event(draft, "approved")
    return draft


def cancel_draft(draft_id):
    draft = get_draft(draft_id)
    if draft["status"] == SENT:
        raise InvalidDraft(f"Draft {draft_id} was already sent.")
    draft.update(status=CANCELLED, approved_at=None, approved_by=None, approved_fingerprint=None)
    _save(draft)
    _event(draft, "cancelled")
    return draft


def _backend():
    """'gmail' (the default when EMAIL_BACKEND is unset) or 'local' (dev: deliver to the sink on 127.0.0.1)."""
    name = os.environ.get("EMAIL_BACKEND", "").strip().lower() or "gmail"
    if name not in ("gmail", "local"):  # a typo must never fall through to a real server
        raise EmailConfigError(f"EMAIL_BACKEND must be 'gmail' or 'local', not '{name[:20]}'. Nothing was sent.")
    return name


def _connect(backend):
    if backend == "local":
        # Hard-wired to loopback: EMAIL_SMTP_HOST is ignored here, so dev mode can't be pointed at a real server.
        # Start the sink first: python email_agent/sink.py
        return smtplib.SMTP(LOCAL_HOST, int(os.environ.get("EMAIL_LOCAL_PORT", LOCAL_PORT)), timeout=SMTP_TIMEOUT)
    host = os.environ.get("EMAIL_SMTP_HOST", "smtp.gmail.com")
    port = int(os.environ.get("EMAIL_SMTP_PORT", "465"))
    return smtplib.SMTP_SSL(host, port, timeout=SMTP_TIMEOUT, context=ssl.create_default_context())


def _credentials():
    user, password = os.environ.get("EMAIL_USER", "").strip(), os.environ.get("EMAIL_PASSWORD", "")
    if not user or not password:
        raise EmailConfigError("EMAIL_USER and EMAIL_PASSWORD are not set in .env, so nothing was sent. "
                               "For Gmail, use an App Password.")
    return user, password


def send_approved_email(draft_id):
    """
    Send the draft over Gmail SMTP, only if it was explicitly approved and hasn't changed since. Sends to the
    one recipient in the draft, nothing else. Raises NotApproved / EmailConfigError / EmailSendError.
    """
    draft = get_draft(draft_id)
    if draft["status"] == SENT:
        raise NotApproved(f"Draft {draft_id} was already sent.")
    if draft["status"] != APPROVED or not draft.get("approved_fingerprint"):
        raise NotApproved(f"Draft {draft_id} is {draft['status']}, not approved. Approve it first.")
    if draft["approved_fingerprint"] != _fingerprint(draft):  # content changed since approval, edit or tampering
        draft.update(status=PENDING, approved_at=None, approved_by=None, approved_fingerprint=None)
        _save(draft)
        _event(draft, "content changed after approval; approval voided")
        raise NotApproved(f"Draft {draft_id} changed after it was approved. Review and approve it again.")

    to = validate_recipient(draft["to"])  # checked again at the last moment
    backend = _backend()  # everything above is identical for every backend; only the SMTP connection differs
    if backend == "gmail":
        user, password = _credentials()
    else:
        user, password = os.environ.get("EMAIL_USER", "").strip() or LOCAL_SENDER, None  # the dev sink needs no login

    msg = EmailMessage()
    msg["From"] = user
    msg["To"] = to  # a single address; there is no Cc or Bcc anywhere in this module
    msg["Subject"] = draft["subject"]
    msg["X-IDX-Draft-ID"] = draft["id"]
    msg.set_content(draft["body"])
    if len(msg.get_all("To")) != 1 or "," in msg["To"] or msg["Cc"] or msg["Bcc"]:
        raise EmailError("Refusing to send: the message must have exactly one recipient.")

    try:
        with _connect(backend) as smtp:
            if password is not None:
                smtp.login(user, password)
            smtp.send_message(msg, from_addr=user, to_addrs=[to])
    except Exception as e:
        # SMTP error text can echo the login; scrub it before it is stored, logged or returned.
        reason = scrub(f"{type(e).__name__}: {e}")
        draft["last_error"] = reason
        _save(draft)
        log.error("[email] draft %s: send failed: %s", draft["id"], reason)
        raise EmailSendError(f"Sending failed ({reason}). The draft is still approved; try again once it's fixed.") from None

    draft.update(status=SENT, sent_at=_now(), last_error=None)
    _save(draft)
    _event(draft, "sent")
    return draft


def preview(draft, max_chars=700):
    body = draft["body"]
    if len(body) > max_chars:
        body = body[:max_chars].rsplit("\n", 1)[0] + "\n…"
    return f"To: {draft['to']}\nSubject: {draft['subject']}\n\n{body}"
