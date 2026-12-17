"""
Week 10: terminal chat that goes through the same handler a real WhatsApp message will.

    python whatsapp/simulate.py --user test                       interactive; Ctrl-D or "quit" to leave
    python whatsapp/simulate.py --user test --reset --say "3 bed homes in Irvine under 1.5M" --say "show me more"

--say runs the given messages in order and exits (the transcript is printed the same way).
--reset deletes this user's saved session first, so a run starts clean.
"""

import argparse
import logging
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from session.session_store import clear_session  # noqa: E402
from whatsapp.handler import on_whatsapp_message, session_key  # noqa: E402


def show(reply):
    """Print the reply as WhatsApp will display it: OpenClaw turns **bold** markdown into *bold*."""
    shown = re.sub(r"\*\*(.+?)\*\*", r"*\1*", reply)
    print("\n".join("  " + line for line in shown.splitlines()))


def turn(message, user):
    print(f"\nYou: {message}")
    print("Bot:")
    show(on_whatsapp_message(message, user))


def main():
    ap = argparse.ArgumentParser(description="Chat with the WhatsApp handler in the terminal.")
    ap.add_argument("--user", default="test", help="simulated WhatsApp user id (one session per id)")
    ap.add_argument("--reset", action="store_true", help="clear this user's session before starting")
    ap.add_argument("--say", action="append", metavar="MSG", help="send this message (repeatable) and exit")
    args = ap.parse_args()
    logging.basicConfig(level=logging.ERROR, stream=sys.stderr)

    if args.reset:
        clear_session(session_key(args.user))
    if args.say:
        for msg in args.say:
            turn(msg, args.user)
        return
    print(f"WhatsApp simulator, user '{args.user}'. Type a message; 'quit' to leave.")
    while True:
        try:
            msg = input("\nYou: ").strip()
        except EOFError:
            break
        if msg.lower() in {"quit", "exit"}:
            break
        if msg:
            print("Bot:")
            show(on_whatsapp_message(msg, args.user))


if __name__ == "__main__":
    main()
