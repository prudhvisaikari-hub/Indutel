# Finishing InduIntel — Your Checklist

This project is fully built and tested up to the boundary of what a
sandboxed environment without internet/Docker/API access can verify. The
five things below are exactly what's left, why they're left, and the
fastest path through each one. Total time: roughly 20–30 minutes if you
already have an Anthropic API key.

Run `python scripts/verify_setup.py` at any point — it checks all five
automatically (except the dashboard, which needs a human clicking) and
gives you a pass/fail summary.

---

## 1. Get an Anthropic API key (2 min)

1. Go to https://console.anthropic.com
2. Create a key under **API Keys**
3. Open `.env` in the project root and set:
   ```
   ANTHROPIC_API_KEY=sk-ant-...
   ```

## 2. Confirm live extraction actually works (5 min)

```bash
pip install -r requirements.txt
python scripts/verify_setup.py
```

Look at the "Live LLM extraction" section. It sends one real request with
known evidence text and checks the model correctly extracts `5.5 kW`. If
it fails, the script prints the raw model response so you can see exactly
what came back — usually it's a prompt-formatting issue, not a code bug.

**If you want to see it in the actual app instead of the test script:**

```bash
uvicorn app.main:app --reload
```

Then in another terminal:
```bash
curl -X POST http://127.0.0.1:8000/documents/upload -F "file=@data/raw/products.csv"
curl -X POST "http://127.0.0.1:8000/products/ingest?filename=products.csv"
curl -X POST http://127.0.0.1:8000/products/MTR001/extract
```

The `/extract` call is the one that hits Claude for real. Check the
response — `value`, `unit`, `confidence`, and `evidence[0].quote` should
all be populated and make sense for whatever evidence you attached.

## 3. Let the embedding model download (2 min, needs normal internet)

```bash
python -c "from app.ai.embeddings import embed_texts; print(len(embed_texts(['test'])[0]))"
```

First run downloads `all-MiniLM-L6-v2` (~90MB) from Hugging Face. Should
print `384`. `verify_setup.py` also checks this and additionally confirms
two unrelated sentences produce a low similarity score — a basic sanity
check that the embeddings are semantically meaningful, not just present.

## 4. Build and run Docker (5 min, needs Docker installed)

```bash
docker compose up --build
```

This starts the API, a Celery worker, and Redis together. Once it's up:

```bash
curl http://127.0.0.1:8000/health
```

Should return `{"status": "healthy"}`. `verify_setup.py` also runs
`docker build` on its own and reports pass/fail with the build log if it
fails.

If you don't have Docker installed: https://docs.docker.com/get-docker/

## 5. (Optional) Point at real Postgres instead of SQLite

SQLite is fine for a prototype/demo. If you want Postgres:

```bash
# example using a local Postgres or a free hosted one (Supabase, Neon, etc.)
export DATABASE_URL="postgresql+psycopg2://user:password@host:5432/induintel"
python scripts/verify_setup.py
```

No code changes needed — `app/db/database.py` reads `DATABASE_URL` and
SQLAlchemy handles the dialect switch.

## 6. Click through the dashboard yourself (5 min)

This one genuinely can't be automated.

```bash
streamlit run frontend/dashboard.py
```

Open the link it prints. Walk the demo flow from the README:
upload → attach PDF → enrich → validate → check evidence → check
conflicts → export. If a page throws an error, the traceback will be
visible in the terminal running Streamlit — that's your fastest debug
loop.

---

## After all six

At that point every piece of the original guide — ingestion, RAG
extraction, validation, persistence, async processing, matching, API,
dashboard, evaluation, Docker — has been run for real, by you, not
assumed. That's the actual definition of "done" for a project like this,
and it's the one thing I can't sign off on from inside a sandbox with no
API key, no Hugging Face access, and no Docker daemon.

If `verify_setup.py` reports a failure you can't figure out, paste the
exact output back and I'll help debug it directly — that's something I
*can* do well regardless of environment.
