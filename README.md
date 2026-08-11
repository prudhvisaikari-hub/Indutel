# InduIntel

Evidence-grounded AI for industrial product intelligence. Ingests product
CSVs and manufacturer PDFs, extracts attributes with an LLM constrained to
retrieved evidence, normalizes units, detects conflicts, scores confidence,
and routes uncertain records to a human review dashboard before export.

## Status: what's actually verified vs. what isn't

Every claim below was checked by running it in this environment, not just
written and assumed to work. Where something couldn't be verified here
(no Docker daemon, no LLM API key, no internet access to Hugging Face),
that's stated explicitly rather than glossed over.

### Verified end-to-end (ran, not just written)

- **Full CRUD pipeline** — upload → ingest → attach PDF → validate →
  approve/reject → export (json/csv/excel), tested through the real
  HTTP API via FastAPI's TestClient.
- **Real persistence (SQLAlchemy)** — proved data survives across
  independent process restarts using a SQLite file, not an in-memory
  dict. Swaps to Postgres via `DATABASE_URL` with zero code changes
  (`postgresql+psycopg2://...`); the SQLAlchemy/psycopg2 layer is
  dialect-agnostic, but a live Postgres server was not available in this
  sandbox to test against directly.
- **Qdrant vector store** — found and fixed a real bug (the installed
  qdrant-client version doesn't have `.search()` anymore, it's
  `.query_points()`) by actually running it, not by reading docs.
  Verified upsert + metadata-filtered search with synthetic vectors.
- **Product matching** — wired into `POST /products/match`, tested:
  exact match found correctly, unmatched product correctly routed to
  human review rather than force-matched.
- **Async task queue (Celery + Redis)** — started a real Redis server
  and a real Celery worker in this sandbox, dispatched a task through
  `POST /products/{id}/extract-async`, and confirmed the worker
  consumed it and returned a result via the Redis backend.
- **Evaluation script** (`scripts/evaluate.py`) — ran it against seeded
  extraction data and confirmed precision/recall/per-attribute recall
  compute correctly (2/3 fields correct → recall 0.667, verified by hand).
- **Extractor's failure-handling logic** — the LLM call itself is
  mocked in tests (see below), but the surrounding logic — prompt
  construction, JSON parsing, the one-shot correction retry, and the
  "never fabricate a value if parsing still fails" fallback — is
  exercised for real and passes.
- **29 automated tests**, all passing: `pytest tests/ -v`.
- **Streamlit dashboard** — launched for real, confirmed it boots with
  no Python errors and serves HTTP 200 / passes its own health check.
  Not clicked through interactively (no browser in this sandbox).

### Written but not verifiable in this sandbox

- **Live LLM extraction** — `api.anthropic.com` is reachable from this
  sandbox, but no API key is available to me here, so the actual call
  in `app/ai/extractor.py` has never executed against a real model.
  Everything around it (parsing, retry, evidence construction) is
  tested via mocks. **You need to set `ANTHROPIC_API_KEY` in `.env` and
  run a real extraction yourself to confirm the prompt behaves as
  expected against live output.**
- **Real sentence-transformer embeddings** — `sentence-transformers` is
  installed and imports fine, but this sandbox can't reach
  `huggingface.co` to download model weights, so the embedding path is
  only proven with synthetic vectors, not the actual `all-MiniLM-L6-v2`
  model. Run it on a machine with normal internet access to confirm.
- **Docker build** — no Docker daemon in this sandbox. The Dockerfile
  is syntactically simple and standard (slim Python base, pip install,
  copy, expose, run) and `docker-compose.yml` wires up API + worker +
  Redis, but neither has actually been built or run.
- **PostgreSQL** — the code is Postgres-ready (`psycopg2-binary` is
  installed, `DATABASE_URL` swaps the dialect), but no Postgres server
  was available to install in this sandbox (package mirror 404s), so
  only SQLite has been exercised.
- **CI** (`.github/workflows/ci.yml`) — written, runs `pytest` and a
  Docker build on push/PR, but has never actually executed on GitHub's
  runners since this repo isn't pushed anywhere.

## What's implemented

- **Schema** (`app/models/product.py`) — every attribute carries value,
  normalized value, unit, confidence, evidence, conflict flag. The LLM
  can never return free-form text.
- **Ingestion** (`app/ingestion/`) — CSV loader with duplicate
  detection; PDF loader with OCR fallback (tesseract is installed and
  available).
- **RAG layer** (`app/ai/`) — chunking, embeddings, Qdrant retrieval,
  strict extraction prompt with exact-quote requirement and a
  correction-retry loop.
- **Matching** (`app/ai/matching.py`) — exact part number → SKU →
  brand+name → fuzzy name, wired into `/products/match`.
- **Validation** (`app/validation/`) — pint unit normalization that
  never guesses a missing unit, deterministic business rules,
  completeness/confidence scoring.
- **Persistence** (`app/db/`) — SQLAlchemy models + repository layer,
  SQLite by default, Postgres-ready.
- **Async processing** (`app/worker/`) — Celery tasks for extraction
  and validation, backed by Redis.
- **API** (`app/api/routes.py`) — all spec endpoints, sync and async
  variants for extraction.
- **Dashboard** (`frontend/dashboard.py`) — 7 pages: upload, catalog,
  detail, evidence, conflicts, metrics, export.
- **Evaluation** (`scripts/evaluate.py`) — precision/recall/completeness
  against a labelled CSV.
- **Tests** (`tests/`) — 29 tests across unit and API-integration level.

## Setup

```bash
cd induintel
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -r requirements.txt
cp .env.example .env        # add your ANTHROPIC_API_KEY
```

## Run it

Backend:

```bash
uvicorn app.main:app --reload
```

Docs at `http://127.0.0.1:8000/docs`.

Dashboard (separate terminal):

```bash
streamlit run frontend/dashboard.py
```

Background worker (needs Redis running — `redis-server`):

```bash
celery -A app.worker.celery_app worker --loglevel=info
```

Tests:

```bash
pytest tests/ -v
```

Evaluation (after extracting the products referenced in the eval set):

```bash
python scripts/evaluate.py --eval-csv data/processed/evaluation.csv
```

## Full stack via Docker Compose

```bash
docker compose up --build
```

Starts the API, a Celery worker, and Redis together. (Written but
unbuilt in this environment — verify on a machine with Docker.)

## Demo flow

1. Upload `data/raw/products.csv` via the dashboard's Upload page.
2. Upload a manufacturer PDF and attach it to a `product_id`.
3. Product Detail → **Enrich Product** (calls the LLM, grounded only in
   the attached PDF chunks).
4. View extracted attributes, evidence quotes, page numbers.
5. **Run Validation** — completeness, confidence, warnings.
6. If conflicted, Conflict Review → inspect both values → Approve/Reject.
7. Export Center → export as JSON/CSV/Excel.

## What to verify yourself before treating this as production-ready

1. Set a real `ANTHROPIC_API_KEY` and run an actual extraction against a
   real PDF — confirm the prompt produces sensible, well-grounded output.
2. Run on a machine with normal internet access so
   `sentence-transformers` can download `all-MiniLM-L6-v2`, then confirm
   vector retrieval quality (not just that the API doesn't error).
3. Build and run the Docker image / Compose stack.
4. Point `DATABASE_URL` at a real Postgres instance and re-run the test
   suite against it (should work unchanged, but confirm).
5. Click through the Streamlit dashboard in a real browser.
6. Calibrate `confidence_approval_threshold` in `app/config.py` against
   labelled examples rather than the default 0.90.
