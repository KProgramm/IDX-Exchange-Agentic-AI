---
name: orchestrator
description: Answer any real estate message in one call, whether it is a listing search ("3 bed homes in Irvine under 1.5M", "show me more"), market stats ("is Pasadena rising?"), similar homes ("homes like the first one"), a term definition ("what does DOM mean"), an email draft, or several of these at once. Use for every incoming WhatsApp message, and for any message that may need more than one of the other real estate skills. Keeps a separate conversation per user id.
---

# Orchestrator (WhatsApp entry point)

One command routes the message to the right agents (search, market stats, recommendations, glossary/RAG, email draft), runs them in parallel when the message needs several, and returns a reply already formatted for WhatsApp. Pass it the user's message exactly as typed, and the sender's WhatsApp id as `--user`.

```bash
~/Desktop/developer/idx/IDX-Exchange-Agentic-AI/.venv/bin/python ~/Desktop/developer/idx/IDX-Exchange-Agentic-AI/whatsapp/handler.py --user "<sender's WhatsApp id>" "<user's message>"
```

Send the printed text back to the user as is. Do not reword it, add listings, or add numbers of your own. The reply uses WhatsApp bold (`*address, city*`) and shows at most 5 listings.

## Rules

- **Always pass the same `--user` for the same person**, and never reuse an id for someone else. The id selects a saved conversation: "show me more" continues that user's last search, and "homes like the first one" compares against the listings that user last saw. Two ids never share anything.
- **Send follow-ups through the same command.** "more", "next", "reset", "start over", "homes like the second one" and "what about under $900k?" only work because the session remembers the earlier search. Don't answer them yourself and don't switch to another skill.
- "the first one" means the first listing in the most recent reply. If the user means an earlier page, they should say "reset" or repeat the search.
- If the command prints `Sorry, I hit an issue. Please try again.`, pass that to the user. Don't retry in a loop and don't make up an answer. Errors are logged for the owner with secrets removed.
- **Email is draft-only.** "email me a market report for Irvine" saves a draft (one recipient, status pending_approval) and replies with a preview and its id. Nothing is sent until the owner approves: "approve <id>" on WhatsApp (accepted only from the allowlisted number), or `python email_agent/cli.py approve <id>` then `send <id>`. Editing a draft voids its approval. Never approve, send or edit a draft on the user's behalf, and never tell the user an email was sent unless the reply says "Approved and sent".

## What it handles

| User says | Agent | Notes |
|---|---|---|
| "a home with a quiet street and a big backyard for kids in Pasadena" | semanticSearch | Describes what the home is like; ranked by meaning within any city or price stated. Results are saved, so "homes like the second one" and "more" work |
| "3 bed homes in Irvine under 1.5M", "more", "reset" | propertySearch | 5 listings per page; "affordable" with no number uses the city's median sold price and says so |
| "is Pasadena rising?", "median price in Tustin", "inventory in Irvine" | marketStats | Sold data runs through the date shown in the reply, not today |
| "homes like the first one", "similar to #368235" | recommendation | Needs a search first; says so if there isn't one |
| "what does DOM mean", "explain list-to-close" | rag | Answers from the glossary and MLS handbook, with sources |
| "email me a market report for Irvine", "email me a digest of homes like the first one", "email a@b.com the property summary for the first one" | emailDraft | Draft only; one recipient; "me" means the default address in .env |
| "find homes in Pasadena and tell me if prices are rising" | several | Blocks in one reply, search first |

## Limits

- Gemini free tier is 5 calls/minute. A message that no rule matches costs one extra call to route it, and a search costs one to parse it. If it is rate limited, the reply asks the user to rephrase or try again; wait a minute.
- California listings only, and market stats come from the sold-data window, which ends before today.
- Plain text only: no photos, no buttons.

To see the raw, unformatted result (for debugging, not for users): `orchestrator/orchestrator.py "<message>" --user <id> --json`.
