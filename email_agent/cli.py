"""
Week 11: command line for the email drafts. Approving is deliberately a separate command from sending.

    python email_agent/cli.py list [--status pending_approval]
    python email_agent/cli.py show <id>
    python email_agent/cli.py approve <id>      records approval of this exact content; sends nothing
    python email_agent/cli.py send <id>         sends, only if approved and unchanged since
    python email_agent/cli.py edit <id> [--to A] [--subject S] [--body B]     voids any approval
    python email_agent/cli.py cancel <id>
    python email_agent/cli.py draft --to A --template market_report --city Irvine
    python email_agent/cli.py draft --to A --template property_card --listing 368235
    python email_agent/cli.py draft --to A --template digest --listing 368235 [--top-k 5]
"""

import argparse
import getpass
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from email_agent import agent, templates  # noqa: E402


def show(d, full=True):
    head = f"[{d['id']}] {d['status']:<17} to {d['to']} | {d['subject']}"
    if not full:
        return head
    extra = f"\n  approved by {d['approved_by']} at {d['approved_at']}" if d["approved_at"] else ""
    extra += f"\n  sent at {d['sent_at']}" if d["sent_at"] else ""
    extra += f"\n  last error: {d['last_error']}" if d["last_error"] else ""
    return f"{head}{extra}\n\n{d['body']}"


def main():
    ap = argparse.ArgumentParser(description="Review, approve and send email drafts.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list"); p.add_argument("--status")
    for name in ("show", "approve", "send", "cancel"):
        sub.add_parser(name).add_argument("id")
    p = sub.add_parser("edit"); p.add_argument("id")
    for f in ("to", "subject", "body"):
        p.add_argument(f"--{f}")
    p = sub.add_parser("draft"); p.add_argument("--to", required=True)
    p.add_argument("--template", required=True, choices=["market_report", "property_card", "digest"])
    p.add_argument("--city"); p.add_argument("--listing", type=int); p.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)

    try:
        if args.cmd == "list":
            drafts = agent.list_drafts(args.status)
            print("\n".join(show(d, full=False) for d in drafts) or "No drafts.")
        elif args.cmd == "show":
            print(show(agent.get_draft(args.id)))
        elif args.cmd == "approve":
            d = agent.approve_draft(args.id, approved_by=f"cli:{getpass.getuser()}")
            print(show(d) + f"\n\nApproved. Nothing has been sent. To send: python email_agent/cli.py send {d['id']}")
        elif args.cmd == "send":
            d = agent.send_approved_email(args.id)
            print(f"Sent draft {d['id']} to {d['to']} at {d['sent_at']}.")
        elif args.cmd == "edit":
            d = agent.edit_draft(args.id, to=args.to, subject=args.subject, body=args.body)
            print(show(d) + "\n\nEdited. Any earlier approval is void: approve it again before sending.")
        elif args.cmd == "cancel":
            print(show(agent.cancel_draft(args.id), full=False) + "  (cancelled)")
        elif args.cmd == "draft":
            if args.template == "market_report":
                t = templates.market_report(args.city or sys.exit("--city is required"))
            elif args.template == "property_card":
                t = templates.property_card(args.listing or sys.exit("--listing is required"))
            else:
                t = templates.recommendation_digest(args.listing or sys.exit("--listing is required"), args.top_k)
            d = agent.draft_email(args.to, t["subject"], t["body"], template=t["template"], requested_by=f"cli:{getpass.getuser()}")
            print(show(d) + f"\n\nDraft saved, pending approval. Not sent. Approve: python email_agent/cli.py approve {d['id']}")
    except (agent.EmailError, templates.NoDataError) as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
