# IDX Exchange: Agentic AI real estate assistant

A WhatsApp assistant for California MLS data. You message it in plain English and it can:

- **Search** active listings ("3 bed homes in Irvine under 1.5M", then "show me more", then "no pool")
- **Answer market questions** from sold data (medians, price direction, inventory, months of supply)
- **Find similar homes** to one you just saw, and check each price against recent sold comps
- **Search by description** ("a home with a quiet street and a big backyard for kids in Pasadena") over listing remarks, using local embeddings. The results go into the session, so "homes like the second one" and "more" work on them
- **Explain real estate and MLS terms** from an indexed primer and field reference (RAG)
- **Draft emails** (market report, property card, recommendation digest) that are never sent until the owner approves

Everything runs on one laptop. The only paid or remote services are Gemini (parsing, routing fallback, RAG answers) and,
optionally, Gmail for sending approved emails.

## How a message flows

```mermaid
flowchart TD
    U["User on WhatsApp"] --> OC["OpenClaw gateway<br/>WhatsApp channel · DM allowlist"]
    OC --> BR["Bridge plugin<br/>before_dispatch hook<br/>owner check · skips the agent"]
    BR -->|"POST /message<br/>127.0.0.1 · secret header"| WH["Webhook server<br/>whatsapp/server.py"]
    WH --> H["on_whatsapp_message()<br/>session key · formatting · error handling"]
    H -->|"approve / send / cancel &lt;id&gt;<br/>owner number only"| GATE
    H --> O["orchestrate()<br/>regex rules first · Gemini fallback"]
    O --> S["search<br/>propertySearch"]
    O --> SM["semantic<br/>semanticSearch"]
    O --> M["market<br/>marketStats"]
    O --> R["recommend<br/>recommendation"]
    O --> K["knowledge<br/>rag"]
    O --> E["email<br/>emailDraft"]
    S --> P[("rets_property<br/>active listings")]
    M --> D[("california_sold<br/>sold data")]
    M --> P
    R --> P
    R --> D
    SM --> V[("Embedding index<br/>listing remarks")]
    SM --> P
    R --> V
    K --> X[("RAG index<br/>primer · metadata · summaries")]
    E -->|"draft only"| DR[("Drafts<br/>pending_approval")]
    DR --> GATE{"Approval gate<br/>owner approves exact content<br/>(hash-bound, one recipient)"}
    GATE -->|"EMAIL_BACKEND=gmail"| GM["Gmail SMTP"]
    GATE -->|"EMAIL_BACKEND=local"| SK["Local sink<br/>.email_outbox/*.eml"]
    S --> SS[("Session files<br/>.sessions/")]
    SM --> SS
    H -->|"formatted reply"| WH
    WH --> BR
    BR --> OC
    OC --> U
```

The same `orchestrate()` is also usable from the command line, so every piece can be tested without WhatsApp.

## Repository layout

| Folder | What it is |
|---|---|
| `parser/` | Natural-language query to filter JSON (Gemini structured output, then Python validation) |
| `search/` | Active-listing SQL (`rets_property`) with pagination, and sold comps |
| `chat/`, `session/` | Multi-turn search and per-user session files |
| `market/` | City/ZIP sold statistics, price trend, inventory (`california_sold`) |
| `embeddings/` | Local MiniLM index over listing remarks, and semantic search |
| `recommend/` | Hybrid similar-listing score plus sold-comp price check |
| `rag/` | Document index (two PDFs and two generated docs) and grounded answers |
| `orchestrator/` | Routes a message to the six agents (search, semantic search, market, recommend, RAG, email), in parallel when it needs several |
| `whatsapp/` | Handler, formatting, localhost webhook, OpenClaw bridge plugin, terminal simulator |
| `email_agent/` | Drafts, approval, sending, templates, local SMTP sink |
| `common/` | Secret redaction shared by logs |
| `skills/` | OpenClaw `SKILL.md` folders, one per capability |
| `tests/` | One `check()`-style script per area |
| `docs/` | `schema_notes.md` (columns and data quirks), `design_decisions.md` (what we did differently, and why) |

## Data

- **`rets_property`**: about 55,000 active listings. Every row is Active.
- **`california_sold`**: about 98,500 closed sales, **2026-03-18 to 2026-09-17, roughly 6 months**. Four rows have typo
  close dates in the future (2028, 2030, 2072); the code ignores them.

Because the sold data is only about 6 months long, "last 12 months" really means 6, there is no year-over-year, and the
first and last calendar months are partial. Every stats result states the real dates it covers.

`rets_property` uses legacy column names: `L_SystemPrice` is price, `L_Keyword2` beds, `LM_Dec_3` baths, `LM_Int2_3`
sqft, `L_Type_` property subtype. The tables are never joined; a listing is compared with sales by city, subtype and
square footage. Full detail: [`docs/schema_notes.md`](docs/schema_notes.md).

## Setup

You need Python 3.13, a MySQL database that holds the two tables, a Gemini API key, and (for WhatsApp) OpenClaw
2026.9.6 or newer with a phone to link.

### 1. Environment

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. `.env` (repo root, never committed)

Create `.env` with these keys. Set values yourself; nothing here has a default except where noted.

| Key | Used for |
|---|---|
| `MYSQL_HOST`, `MYSQL_USER`, `MYSQL_PASSWORD`, `MYSQL_DATABASE` | Database connection |
| `GEMINI_API_KEY` | Query parsing, routing fallback, RAG answers |
| `GEMINI_MODEL` | Optional; defaults to `gemini-3.5-flash-lite` |
| `WHATSAPP_WEBHOOK_SECRET` | Shared secret between the bridge plugin and the webhook, 24+ characters. Generate one with `python -c "import secrets; print(secrets.token_urlsafe(32))"` |
| `WHATSAPP_APPROVERS` | Comma-separated numbers (E.164, e.g. `+1XXXXXXXXXX`) allowed to approve emails over WhatsApp. Empty means nobody |
| `WHATSAPP_WEBHOOK_PORT` | Optional; default 8765 |
| `EMAIL_BACKEND` | `local` (dev sink) or unset for Gmail. Any other value is refused |
| `EMAIL_DEFAULT_TO` | What "email **me**" resolves to |
| `EMAIL_USER`, `EMAIL_PASSWORD` | Gmail address and an App Password. Only read when sending through Gmail |
| `EMAIL_LOCAL_PORT` | Optional; default 8025 |

`chmod 600 .env`.

### 3. Build the indexes

```bash
python embeddings/build_index.py          # listing remarks, local MiniLM; resumable; writes data/embeddings/
python rag/cli.py --build                 # RAG index; writes data/rag/
```

The RAG build reads four files from `~/Desktop/developer/idx/data/docs/` (outside the repo): the Real Estate Data
Analysis Primer PDF, the Trestle Property MetaData PDF, and two Markdown files that `rag/gen_docs.py` generates from the
live database. Nothing else in that folder is opened. The first run downloads the MiniLM model (about 90 MB).

### 4. OpenClaw skills (optional; the WhatsApp path doesn't need them)

```bash
bash scripts/reinstall_skills.sh          # installs every folder in skills/, restarts the gateway, lists them
```

### 5. WhatsApp

```bash
# the channel and the bridge
openclaw plugins install @openclaw/whatsapp
openclaw plugins install --link ./whatsapp/plugin --force
```

Then patch the config (back up `~/.openclaw/openclaw.json` first). Use your own number and the secret from `.env`:

```json5
{
  channels: { whatsapp: {
    dmPolicy: "allowlist",          // only numbers in allowFrom can talk to the bot
    allowFrom: ["+1XXXXXXXXXX"],
    selfChatMode: true,             // lets you message yourself when linking a personal number
    groupPolicy: "disabled",        // ignore every group
    responsePrefix: "",             // no "[agent]" prefix on replies
  } },
  messages: { responsePrefix: "" },
  plugins: { entries: { "idx-whatsapp-bridge": {
    enabled: true,
    config: { allowedSender: "+1XXXXXXXXXX", secret: "<WHATSAPP_WEBHOOK_SECRET>" },
  } } },
}
```

Apply with `openclaw config patch --file patch.json5 --dry-run`, then again without `--dry-run`. Delete the patch file
afterwards: it contains the secret. Then link the phone (this prints a QR code, scan it from WhatsApp, Linked Devices):

```bash
openclaw channels login --channel whatsapp
openclaw channels status
```

### 6. Start the services

```bash
python whatsapp/server.py                 # webhook on 127.0.0.1:8765; loads the models once (about 15 s), then serves
python email_agent/sink.py                # only for EMAIL_BACKEND=local: SMTP sink on 127.0.0.1:8025
```

Run each in its own terminal, or with `nohup ... &`. A macOS LaunchAgent for the webhook is not used, because launchd
jobs can't read `~/Desktop` without Full Disk Access for Python (`whatsapp/ai.idx.whatsapp-webhook.plist` is there if you
move the repo or grant it). Check the webhook with `curl http://127.0.0.1:8765/health`.

## Using it without WhatsApp

Every agent has a command line. Only the ones marked **Gemini** call it.

| Agent | Command |
|---|---|
| Query parser (**Gemini**) | `python parser/parse_query.py "3 bed condos in Irvine under 1.5M"` |
| Listing search | `python search/search_listings.py "3 bed condos in Irvine under 1.5M"` (**Gemini**), or `--filters '{"city": "Irvine"}'` (none); `--page 2`, `--comps` |
| Conversational search | `python chat/converse.py --user-id demo` (interactive; "more", "reset") |
| Market stats | `python market/cli.py Irvine` (`--only summary\|trend\|inventory`, `--type Condominium`, `--json`) |
| Semantic search | `python embeddings/cli.py "charming craftsman with mountain views" --top-k 10` (also reachable through the orchestrator and WhatsApp: describe the home in plain words) |
| Recommendations | `python recommend/recommend.py 368235` (`--mode both`, `--json`, `--dup-report`) |
| RAG | `python rag/cli.py "What does DOM mean?"` (**Gemini**); `--retrieve-only` for none |
| Orchestrator | `python orchestrator/orchestrator.py "Find homes in Pasadena and tell me if prices are rising" --user demo` (`--json`) |
| WhatsApp handler | `python whatsapp/handler.py --user demo "show me more"` |
| WhatsApp simulator | `python whatsapp/simulate.py --user demo` (interactive), or `--say "msg" --say "msg"`; `--reset` clears the session |
| Email drafts | `python email_agent/cli.py list \| show <id> \| approve <id> \| send <id> \| edit <id> \| cancel <id>` |
| Draft from a template | `python email_agent/cli.py draft --to you@example.com --template market_report --city Irvine` (also `property_card`, `digest` with `--listing <id>`) |

## Email safety

- A draft is saved as `pending_approval` and **nothing is sent**.
- Approval is its own step (`approve <id>` on the command line, or "approve `<id>`" on WhatsApp from an allowlisted number).
  It is tied to the exact recipient, subject and body. Editing the draft, or the file, voids it.
- One recipient per draft, validated; no Cc or Bcc; at most 50 rows of any query in an email; credentials are read only at
  send time and never logged.
- The orchestrator can only create drafts. It cannot approve or send.
- On WhatsApp, "approve `<id>`" approves **and sends**. On the command line they are two commands (`approve`, then `send`).

## Tests

Each file is a plain script that prints `PASS`/`FAIL` per check and exits non-zero on any failure.

```bash
for t in tests/test_*.py; do echo "== $t"; python "$t" | tail -1; done
```

| File | Needs |
|---|---|
| `test_session`, `test_orchestrator`, `test_whatsapp`, `test_email`, `test_embeddings` | Nothing: agents, SMTP, Gemini, the DB and the model are mocked |
| `test_rag` | Mocked, plus one block against the real `data/rag/` index (skipped if it isn't built) |
| `test_search` | The database |
| `test_stats`, `test_recommend` | The database for the `live:` checks (stats skips them if it can't connect) |
| `test_parser` | `GEMINI_API_KEY`; 13 live calls, so it can hit the free-tier rate limit |

`test_orchestrator` and `test_whatsapp` write sessions and drafts to temporary folders, never to `.sessions/` or
`.email_drafts/`.

## More

- [`docs/schema_notes.md`](docs/schema_notes.md): which columns each module uses, and the data quirks
- [`docs/design_decisions.md`](docs/design_decisions.md): where each week diverged from the reference approach, and why
