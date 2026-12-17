"""
Week 11 dev tool: a local SMTP sink. Receives mail on 127.0.0.1 and saves each message as a .eml file in
.email_outbox/ (gitignored). Nothing is relayed anywhere. Used when EMAIL_BACKEND=local is set in .env.

    python email_agent/sink.py [--port 8025]

Then: python email_agent/cli.py send <id>   and look in .email_outbox/
"""

import argparse
import re
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from aiosmtpd.controller import Controller  # noqa: E402

OUTBOX = ROOT / ".email_outbox"


class SaveToFile:
    def __init__(self, outbox):
        self.outbox = Path(outbox)

    async def handle_DATA(self, server, session, envelope):
        raw = envelope.original_content or envelope.content
        m = re.search(rb"^X-IDX-Draft-ID:\s*([0-9a-f]{6})\s*$", raw, re.M)
        tag = m.group(1).decode() if m else "mail"
        self.outbox.mkdir(exist_ok=True, mode=0o700)
        path = self.outbox / f"{datetime.now():%Y%m%d-%H%M%S}-{tag}.eml"
        path.write_bytes(raw)
        path.chmod(0o600)
        print(f"saved {path.name}  ({len(raw)} bytes)  from {envelope.mail_from} to {', '.join(envelope.rcpt_tos)}", flush=True)
        return "250 Message saved to the local outbox"


def make_controller(port, outbox=OUTBOX):
    return Controller(SaveToFile(outbox), hostname="127.0.0.1", port=port)  # loopback only


def main():
    ap = argparse.ArgumentParser(description="Local SMTP sink that saves mail as .eml files.")
    ap.add_argument("--port", type=int, default=8025)
    args = ap.parse_args()
    controller = make_controller(args.port)
    controller.start()
    print(f"sink listening on 127.0.0.1:{args.port}, saving to {OUTBOX}", flush=True)
    try:
        while True:  # the controller runs in its own thread; keep this one alive until Ctrl-C
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
    finally:
        controller.stop()


if __name__ == "__main__":
    main()
