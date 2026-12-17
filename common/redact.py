"""
Removes secrets from text before it is logged or stored. Used by the WhatsApp handler and the email agent.

Two layers: the values of credential-looking environment variables (anything whose name contains KEY, PASS,
TOKEN, SECRET, HOST, USER or SID, which covers EMAIL_PASSWORD, GEMINI_API_KEY, MYSQL_*), and patterns for
keys, bearer tokens and "password=..." fragments.
"""

import os
import re

_SECRET_ENV = re.compile(r"KEY|PASS|TOKEN|SECRET|HOST|USER|SID", re.I)
_SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),                                   # Google API keys
    re.compile(r"\b(?:sk|pk|key|tok)[-_][A-Za-z0-9_\-]{16,}"),                # generic provider keys
    re.compile(r"(?i)\b(password|passwd|pwd|token|api[_-]?key|secret|authorization)\b(\s*[=:]\s*|\s+)\S+"),
    re.compile(r"(?i)\bBearer\s+\S+"),
]


def scrub(text):
    """Remove secrets from text before it is logged: values of credential-looking env vars, and key patterns."""
    text = str(text)
    for name, value in os.environ.items():
        if value and len(value) >= 4 and _SECRET_ENV.search(name):
            text = text.replace(value, "[redacted]")
    for pat in _SECRET_PATTERNS:
        text = pat.sub(lambda m: (m.group(1) + "=[redacted]") if m.lastindex else "[redacted]", text)
    return text
