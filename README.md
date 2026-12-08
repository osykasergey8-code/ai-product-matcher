# AI Product Matcher

**Find the same product across online stores — even when every store names it differently — and see who sells it cheaper.**

![AI Product Matcher](docs/1_cover.png)

Simple text matching fails on e-commerce data. *"Jura J10 Twin Superautomatic Espresso Machine"* and *"JURA J10 Twin Espresso Machine"* are the same item, while *"Mazzer Mini"* and *"Mazzer Mini G"* are **different** models. This project combines fast fuzzy matching with an LLM that checks each pair against a strict checklist, then builds a like-for-like price comparison.

## Results from a real run

Three US coffee-equipment Shopify stores, December 2026:

| Metric | Value |
|---|---|
| Products collected | ~3,000 |
| Used / open-box listings excluded | 410 |
| Pairs checked by the AI | 110 |
| Identical products matched | 27 |
| Same price in every store | 22 |
| Largest price gap | **23.1%** — same grinder at $2,925 vs $3,600 |

![Price comparison](docs/2_price_comparison.png)

The AI rejects look-alikes that would break the comparison:

![AI decisions](docs/3_ai_decisions.png)

> Prices change daily; the numbers above are a snapshot of one run.

## How it works

```
Shopify stores ──► scraper ──► filter ──► fuzzy candidates ──► AI checklist ──► groups ──► Excel / JSON
 /products.json   robots.txt   used /     RapidFuzz top-k      LangChain +       every pair in a
                  rate limit   open-box                         OpenAI, cached    group must agree
```

1. **Collect** — public `/products.json` of each Shopify store. Checks `robots.txt`, waits between requests, retries on errors, stops at a page limit.
2. **Filter** — drops used, open-box, refurbished and demo listings: their prices are not comparable with new items.
3. **Candidates** — RapidFuzz keeps the 3 most similar listings per product in every other store. Cheap, no API cost.
4. **AI checklist** — for each candidate pair the model answers five questions: same brand? exact same model (including suffixes like *G, Pro, Timer*)? same size? both new? main product, not a part? The verdict is computed from the answers, so the model cannot say "match" while its own checks fail. Decisions are cached in SQLite, so re-runs only pay for new pairs, and `max_llm_checks` caps the cost.
5. **Group** — confirmed pairs are merged across stores. If a 3-store group is not consistent on every pair, it is skipped instead of reported.
6. **Report** — Excel with *Summary*, *Price Comparison* (gaps ≥ 15% highlighted, equal prices marked as a tie) and *AI Match Log*.
7. **Ask** — a LangChain agent answers questions about the results using four data tools, e.g. *"Which store is cheaper on Rocket machines?"*
8. **Automate** — FastAPI endpoints (`/run`, `/summary`, `/ask`) and an n8n workflow template for a daily run with a Telegram summary.

## Quick start (Windows)

```
setup.bat            creates .venv, installs requirements, creates .env
                     -> put your OPENAI_API_KEY in .env
                     -> list the stores in config.json
test.bat             14 offline tests, no API key needed
run.bat              full run, writes output\price_comparison_*.xlsx
ask.bat              ask the AI agent a question
serve.bat            HTTP API on http://127.0.0.1:8000
```

macOS / Linux:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add your key
python -m pytest -q
python -m apm run
python -m apm ask "Which store is cheapest overall?"
```

**Free alternative to OpenAI:** set `OPENAI_BASE_URL=http://localhost:11434/v1` and an Ollama model in `.env`.

## Configuration

`config.json`:

| Key | Meaning |
|---|---|
| `stores` | list of `{"name", "url"}` Shopify stores |
| `exclude_keywords` | titles with these words are skipped (default: open box, used, refurbished, demo, b-stock, pre-owned) |
| `candidates_per_product` | fuzzy candidates per product and store |
| `min_fuzzy_score` | minimum similarity (0–100) to send a pair to the AI |
| `max_llm_checks` | cost cap: maximum AI checks per run |
| `min_confidence` | minimum AI confidence to accept a match |
| `request_delay_sec`, `max_pages_per_store` | politeness limits |

## Project structure

```
apm/
  scraper.py     Shopify collection, robots.txt, retries
  matcher.py     filter, fuzzy candidates, AI verification, consistent grouping
  llm.py         LangChain prompt, checklist schema, SQLite cache
  report.py      comparison table, summary, Excel
  pipeline.py    end-to-end run
  agent.py       LangChain agent with data tools
  api.py         FastAPI service
n8n/             workflow template (daily run + Telegram)
tests/           offline tests with fake LLMs
```

## Stack

Python 3.11+ · LangChain 1.x · OpenAI API · RapidFuzz · pandas · openpyxl · FastAPI · SQLite · pytest · n8n

## Responsible scraping

Only public product data: no personal data, no logins, no protection bypass. The scraper respects `robots.txt` and rate limits. Check each store's terms of use before running it on a schedule.

## License

MIT
