"""
Week 10: localhost webhook around on_whatsapp_message. The OpenClaw plugin (whatsapp/plugin/) POSTs each
incoming WhatsApp DM here and sends back the reply.

    POST /message   {"message": "...", "user_id": "..."}   header X-Webhook-Secret: <secret>
                    -> 200 {"reply": "..."}
    GET  /health    -> 200 {"ok": true}                    (no secret, reveals nothing)

- Bound to 127.0.0.1 only. Anything that can reach the port must still know the shared secret, which is read
  from WHATSAPP_WEBHOOK_SECRET in .env and compared in constant time. With no secret set the server won't start.
- The embedding model, the RAG index and the recommender's listing table are loaded once at startup, so the
  first WhatsApp message isn't slow. (Restart the server to pick up new listings in the recommender.)
- Request bodies are capped at 16 KB. Messages and user ids are never written to the log; only a short hash.

Usage:
    python whatsapp/server.py [--port 8765] [--no-warmup]
"""

import argparse
import hashlib
import hmac
import json
import logging
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from whatsapp.handler import ERROR_REPLY, on_whatsapp_message, scrub, session_key  # noqa: E402

HOST = "127.0.0.1"
DEFAULT_PORT = 8765
MAX_BODY = 16 * 1024
log = logging.getLogger("whatsapp.server")


def warm_up():
    """Load everything the first real message would otherwise load. Failures are logged, not fatal."""
    t = time.time()
    try:
        from rag import index as rag_index

        _, _, meta = rag_index.load_index()
        rag_index._model(meta["model"])
        from recommend import recommend as rec

        rec._load()
        log.info("warm-up done in %.1fs", time.time() - t)
    except Exception as e:
        log.error("warm-up failed (first message will be slow): %s", scrub(e))


def make_handler(secret):
    secret_bytes = secret.encode()

    class Handler(BaseHTTPRequestHandler):
        server_version = "wa-webhook"

        def log_message(self, fmt, *args):  # default access log would print client addresses; we log ourselves
            pass

        def _send(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, {"ok": True})
            self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/message":
                return self._send(404, {"error": "not found"})
            given = self.headers.get("X-Webhook-Secret", "").encode()
            if not hmac.compare_digest(given, secret_bytes):
                log.warning("rejected request: bad or missing secret")
                return self._send(401, {"error": "unauthorized"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if not 0 < length <= MAX_BODY:
                return self._send(413 if length > MAX_BODY else 400, {"error": "bad body size"})
            try:
                body = json.loads(self.rfile.read(length))
                message, user_id = body["message"], body["user_id"]
                if not isinstance(message, str) or not isinstance(user_id, str) or not user_id.strip():
                    raise ValueError
            except (ValueError, KeyError, TypeError):
                return self._send(400, {"error": "expected JSON {message: str, user_id: str}"})

            t = time.time()
            reply = on_whatsapp_message(message, user_id)  # never raises
            log.info("user=%s handled in %.1fs (%s)", session_key(user_id)[3:11], time.time() - t,
                     "error reply" if reply == ERROR_REPLY else "ok")
            self._send(200, {"reply": reply})

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Localhost webhook for the WhatsApp handler.")
    ap.add_argument("--port", type=int, default=int(os.environ.get("WHATSAPP_WEBHOOK_PORT", DEFAULT_PORT)))
    ap.add_argument("--no-warmup", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    secret = os.environ.get("WHATSAPP_WEBHOOK_SECRET", "")
    if len(secret) < 24:
        sys.exit("WHATSAPP_WEBHOOK_SECRET must be set in .env (at least 24 characters).")
    if not args.no_warmup:
        warm_up()
    server = ThreadingHTTPServer((HOST, args.port), make_handler(secret))
    server.daemon_threads = True
    log.info("listening on http://%s:%d", HOST, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
