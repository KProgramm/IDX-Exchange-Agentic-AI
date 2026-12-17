# Design decisions

One section per week: where this project diverged from the reference approach (the IDX handbook samples, or the
obvious first version) and why. Each entry is something that is visible in the code; the file is named where it is.
Where the handbook is mentioned, the point is only what the code comments and tests record about it.

## Week 1: Architecture
- **Two different routers, and they are not the same thing.**
  - **Over WhatsApp, routing is the orchestrator's rules** (Week 9): regular expressions first, a Gemini classification
    only when no rule matches. The OpenClaw agent and the `SKILL.md` descriptions are not involved; the bridge plugin
    answers before the agent runs.
  - **Skill descriptions route only the individual OpenClaw skills** (`search-listings`, `market-stats`, `recommend`,
    `semantic-search`, `rag`, and the `orchestrator` skill). There, the model reads each `SKILL.md` description and picks
    one, so each description says when to use the skill *and when not to* (for example, `recommend` says not to use it for
    searching from scratch).
- **The model only fills in parameters; it never writes SQL.** Every query is parameterized.
- **Gemini** is the LLM throughout. The free tier allows about 5 calls a minute, which shaped later weeks (see Week 9).

## Week 2: Natural-language query parser (`parser/parse_query.py`)
- **A Gemini structured-output schema plus a plain-Python `validate()`**, instead of the handbook's regex parser. The
  tests list cases the regex version gets wrong: "1,800 sq ft", "no pool", "Irvine condos", HOA limits, "2.25 million".
- **The schema fields are all nullable with no defaults** (Gemini's schema rejects defaults), so "not mentioned" is
  `null`, never a guess. `pool: false` ("no pool") and `pool: null` ("didn't say") are different answers and are kept
  different all the way to SQL.
- **`validate()` runs after the model**, so a negative price or an invented property type can't reach the database.
- **`temperature=0`**, so the same query gives the same filters.

## Week 3: Query layer (`search/search_listings.py`)
- **Columns are listed by name, never `SELECT *`**, so private fields can't leak into a reply.
- **Hard cap of 50 rows per call**, and `ORDER BY ListingContractDate DESC, id`. The `id` tie-break keeps pagination
  stable: pages never repeat or skip a listing.
- **A listing with no HOA fee passes an HOA cap**, and `pool: false` matches NULL as well as `''`. Absent data is not
  treated as a violation.

## Week 4: Conversational search (`chat/converse.py`, `session/session_store.py`)
- **Session state lives in a JSON file per user**, not in memory, because OpenClaw runs each skill as a fresh
  subprocess. Anything held in a Python variable would be gone by the next message.
- **"more", "next", "reset" are matched with plain string checks**, with no Gemini call, so navigation is free and
  instant. Everything else gets at most one parser call.
- **At most two clarifying questions** (city, then budget), then the search runs with what it has.
- **Sessions expire after 60 minutes**, and the user id is reduced to safe characters so it can never point outside
  `.sessions/`.
- Fixed in Week 10: a search with no results used to leave the previous search's listings in the session, so "homes like
  the first one" would silently recommend against a listing the user was no longer looking at.

## Week 5: Market statistics (`market/stats.py`)
- **Median is computed in pandas**, because MySQL has no `MEDIAN()`. A median is also the honest "typical price" for
  skewed sale prices (a test checks the median sits below the mean).
- **One property subtype per call, Single Family by default.** There is deliberately no "all residential" mode: a blend
  of condos and houses describes neither.
- **Windows are measured back from the newest valid sale, not from today.** The sold data stops at a fixed date, and four
  typo `CloseDate`s (2028, 2030, 2072) would otherwise move the window. Results report `months_covered`, never the
  requested number of months. See `schema_notes.md`.
- **Months of supply uses the months of data that exist**, so a short history doesn't understate the sales pace.

## Week 6: Semantic search (`embeddings/`)
- **Local `all-MiniLM-L6-v2` instead of a paid embedding API** (the reference approach is OpenAI). It runs on the
  laptop, has no per-call cost or rate limit, and makes the whole recommend and RAG path work with no network.
- **Each listing is embedded as a short structured header followed by the remarks**, because the model cuts off at about
  1,000 characters; the facts come first so they are never the part that is truncated.
- **Remarks under 80 characters are skipped** (436 listings): nothing to match on.
- **The build is resumable**, with a checkpoint every 2,000 rows.
- **Search can be restricted by the same filters as the structured search** (city, price, beds...). It first asks SQL which
  listings pass the filters, then ranks only those by similarity. Taking the statewide top N and filtering afterwards would
  return few or no results for a city that isn't near the top.

## Week 7: Recommendations (`recommend/recommend.py`)
- **Same point maxes as the handbook (price 20, beds 15, city 15, sqft 10, semantic 40) with different scoring inside
  each**:
  - **Relative scoring.** Price and sqft score on the percentage gap from the target (full points at 0%, zero at 40%
    apart), instead of absolute dollar or sqft tiers. A $200k gap means different things at $500k and at $3M.
  - **Graded beds** (15 / 10 / 5 / 0 for 0 / 1 / 2 / 3+ apart) instead of exact-or-nothing. 3 vs 9 no longer scores
    the same as 3 vs 4.
  - **Rescaled cosine.** Real MiniLM cosines between listings have p10 near 0.35 and p90 near 0.59, so `cos * 40` would
    spread 80% of candidates across about 8 points. Fixed bounds (0.30 maps to 0, 0.90 to 40) restore the range.
  - **Property type is a hard filter**: a condo is never recommended to someone who liked a house.
- **Comp validation uses the median $/sqft** of sold comps in the same city and subtype with area within 20%, times the
  listing's sqft. The median resists a few outlier sales. With fewer than 5 comps the answer is "insufficient comps",
  never a price opinion.
- **Same-property duplicates are removed only where remarks are near-identical *and* the address matches** (and no parcel
  conflict). Copied marketing text across different properties is kept.
- **Placeholder prices (under $10,000) are never scored.** The reply says so.
- **No Gemini calls at all**: scoring is one vectorised numpy pass over every candidate, with no prefilter that could
  miss a good match.

## Week 8: RAG (`rag/`)
- **Local embeddings again; one Gemini call per question, to write the answer.** Retrieval costs nothing.
- **Answers may use only the retrieved passages and must cite them** (`[primer p.3]`). If the context doesn't contain
  the answer, the model must say so instead of using what it already knows.
- **Answers are plain text.** The chat app doesn't render math or markdown, and the source documents contain formulas, so
  the model sometimes answered in LaTeX (`$\\text{ClosePrice} / \\text{ListPrice}$`). The prompt now asks for plain text, and
  `to_plain_text()` strips LaTeX and markdown from whatever comes back (and from the fallback passage). Dollar amounts and
  `[source]` citations are left alone.
- **On a rate limit (429), the user still gets the best matching passage**, not an error.
- **Only four named files are ever opened**, and they live outside the repo, so nothing like `.env` can be indexed by
  accident. Two of the four (schema reference, market summaries) are generated from the live database so they can't drift
  from it.

## Week 9: Orchestrator (`orchestrator/orchestrator.py`) and the `use_pure` fix
- **Regex rules route first; Gemini only classifies when no rule matches.** Most messages cost zero routing calls, which
  matters at 5 calls a minute. At most 1 call to route, 1 to parse filters (shared by search and market), 1 to answer a
  RAG question.
- **Six agents, with free-text descriptions routed to semantic search.** A message that describes a home ("a quiet street
  and a big backyard for kids") goes to `semanticSearch`; one that states filters (beds, price, pool, view, HOA) goes to
  `propertySearch`. "Pool" and "view" are deliberately not description words, because they are columns. A message with
  both ("3 bed house with a big backyard under 1.5M") goes to semantic search, which applies the stated filters itself. A
  question about a term ("what is a fixer upper home") stays knowledge. Semantic results are saved to the session like any
  search, so "homes like the second one" and "more" work on them. Without a city the search is statewide, with a tip to add one.
- **A message matching several intents runs its agents in parallel threads** and merges the text. Email is the exception
  and runs last, because its draft quotes what the others found.
- **A failed agent is reported, not raised.** The other agents' results still go out.
- **The MySQL driver runs with `use_pure=True`.** The C extension segfaulted when the parallel agents connected from
  different threads while Gemini's HTTPS client was also running. The pure-Python driver is slower per query, and the crash did not
  recur in testing. See the comment in `db/connection.py`.
- **"Affordable" with no number means the city's median sold price**, and the reply says that is what it did.

## Week 10: WhatsApp (`whatsapp/`)
- **A plugin bypasses the agent.** The OpenClaw `before_dispatch` hook claims the owner's WhatsApp DMs and answers with
  the webhook's text, so no general-purpose LLM sits between the user and the orchestrator. That means no extra model call
  per message, no paraphrasing of the formatted reply, and no chance of the agent running a script. The alternative of
  letting the agent run `handler.py` as a skill needed Code Mode disabled and widened what that agent could execute.
- **A localhost webhook (`127.0.0.1` only, shared-secret header, constant-time compare)** instead of the plugin shelling
  out. The embedding model, the RAG index and the recommender's listing table load once at startup instead of per message.
- **Fail closed in three places**: WhatsApp `dmPolicy: allowlist` and `groupPolicy: disabled`; the plugin re-checks the
  sender and refuses a non-local webhook URL; the webhook requires the secret. If the webhook is down the user gets a
  fixed apology, not an improvised answer.
- **Sessions are keyed by a hash of the WhatsApp id.** Two ids can never collide into one session file, and phone numbers
  don't appear in file names or logs. Errors are logged with secrets and the user id removed.
- **Bold is written `**x**`.** OpenClaw converts markdown before sending, so a single `*x*` arrives as italics. This was
  verified against the installed converter.
- Why a LaunchAgent for the webhook isn't used: macOS blocks launchd jobs from reading `~/Desktop`. Run the server from a
  terminal, or grant Python Full Disk Access.

## Week 11: Email with an approval gate (`email_agent/`)
- **Approval is a separate, explicit step bound to a hash of the exact recipient, subject and body.** Editing a draft
  clears the approval; editing the file on disk behind the system's back is caught at send time; a forged "approved"
  status without a matching hash is refused. Approval is about *this text to this person*, not about a draft id.
- **The orchestrator can only create drafts.** It imports `draft_email` and nothing else, and a test enforces that.
  "approve <id>" is handled in the WhatsApp handler, which is the only layer that knows the real sender, and only for
  numbers in `WHATSAPP_APPROVERS`. An empty list means nobody.
- **One recipient per draft, strictly validated.** No lists, display names or whitespace. Newlines are rejected so a
  recipient or subject can't smuggle in a `Bcc:` header. There is no Cc or Bcc code path.
- **At most 50 rows of any query go into an email.**
- **Credentials are read in exactly one place, inside the send function**, and error text is scrubbed before it is
  logged, stored or returned (SMTP servers can echo the login).
- **The package is `email_agent/`, not `email/`**, because a top-level `email` package would shadow Python's own `email`
  module, which `smtplib` imports.
- **Dev mode (`EMAIL_BACKEND=local`)** delivers to a loopback SMTP sink that writes `.eml` files. It is wired in at the
  SMTP connection only, so every approval check is identical. The host is hard-wired to `127.0.0.1`, and an unknown
  backend value is refused rather than falling through to Gmail.
- **The market headline only compares complete calendar months** and names the ones it leaves out (a month the data ends
  partway through is not "full"), however many months of data there are.

## Week 12: Packaging
- Routing and answer fixes found while rehearsing the demo: description search routed through the orchestrator (Week 9
  note), plain-text RAG answers (Week 8 note), and this file's Week 1 correction.
- No other new features. `requirements.txt` pins only what the repo imports, the README is rewritten, and the schema and design
  notes were written from the code.
