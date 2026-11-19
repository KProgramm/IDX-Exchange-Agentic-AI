---
name: rag
description: Answer questions about real estate concepts, MLS/RESO field definitions, database columns and market terminology from indexed source documents (e.g. "What does DOM mean?", "What columns are in california_sold?", "What is a list-to-close ratio?", "What does L_Keyword2 mean?"). Use for definitions and "what is / what does ... mean" questions. Do NOT use for live listing searches (search-listings), market numbers for a specific city (market-stats), or recommendations.
---

# RAG (document Q&A)

Run the CLI with the question as one quoted argument. It retrieves the 4 closest chunks from a local index (local model, no paid embedding API), then makes ONE Gemini call to answer from those chunks only:

```bash
~/Desktop/developer/idx/IDX-Exchange-Agentic-AI/.venv/bin/python ~/Desktop/developer/idx/IDX-Exchange-Agentic-AI/rag/cli.py "What does DOM mean?"
```

Options:

- `--retrieve-only`: skip the Gemini call and print only the chunks with source and score. Use it if you can answer from the chunks yourself, or if the free tier (5 requests/minute) is exhausted.
- `--top-k N`: number of chunks (default 4).
- `--build`: rebuild the index. Only needed after the source documents change; it regenerates the schema and market-summary docs from the database.

Indexed sources: `primer` (Real Estate Data Analyst Primer), `trestle` (Trestle RESO field definitions), `market_summaries` (Week 5 stats for the top 25 cities), `schema_reference` (columns of california_sold and rets_property, including the legacy rets_property names like L_SystemPrice, L_Keyword2, LM_Dec_3, LM_Int2_3).

How to answer:

- Relay the CLI's answer and its source labels. Do not add facts from your own knowledge: if it says "The indexed documents don't contain this", tell the user that and stop. It is the correct result for out-of-scope questions such as tax rates or legal advice.
- On "HTTP 429" the CLI exits with an error and prints the retrieved chunks anyway. Tell the user it was rate limited, then answer from the printed chunks if they contain the answer, citing the source shown. Do not retry in a loop; wait about a minute.
- Scores are a relative ranking within one query, not a percent match.
- The market summaries describe the real data window stated in them (sold data covers about 6 months, not the 12 requested). Quote that window when you use their numbers, and send city-specific number questions to market-stats.
- If the CLI says the index is missing, tell the user to run `rag/cli.py --build`.
- If the question contains double quotes, remove them before passing it in.
