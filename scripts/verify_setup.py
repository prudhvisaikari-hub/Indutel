#!/usr/bin/env python3
"""
Verification script for the parts of InduIntel that could NOT be tested
inside the build sandbox: live LLM calls, real embeddings, Postgres, and
Docker. Run this on your own machine after setup.

Usage:
    python scripts/verify_setup.py

Each check is independent — if one fails, the others still run, and you
get a clear pass/fail summary at the end instead of a stack trace.
"""

import os
import sys
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

RESET = "\033[0m"
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"


def ok(msg):
    print(f"{GREEN}[PASS]{RESET} {msg}")


def fail(msg):
    print(f"{RED}[FAIL]{RESET} {msg}")


def skip(msg):
    print(f"{YELLOW}[SKIP]{RESET} {msg}")


results = {}


def check_env_file():
    print("\n--- 1. Environment ---")
    if not Path(".env").exists():
        fail(".env not found. Run: cp .env.example .env  (then edit it)")
        results["env_file"] = False
        return

    ok(".env file exists")
    results["env_file"] = True

    from dotenv import load_dotenv
    load_dotenv()

    provider = os.environ.get("LLM_PROVIDER", "gemini").lower()
    if provider in ("gemini", "google"):
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")
        if not key or key == "your-key-here":
            fail("GEMINI_API_KEY is not set (still the placeholder). Edit .env and add your key.")
            results["api_key_set"] = False
        else:
            ok(f"GEMINI_API_KEY is set (starts with {key[:8]}...)")
            results["api_key_set"] = True
    else:
        key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not key or key == "your-key-here":
            fail("ANTHROPIC_API_KEY is not set (still the placeholder). "
                 "Edit .env and add your real key from console.anthropic.com")
            results["api_key_set"] = False
        else:
            ok(f"ANTHROPIC_API_KEY is set (starts with {key[:8]}...)")
            results["api_key_set"] = True


def check_live_llm_extraction():
    print("\n--- 2. Live LLM extraction ---")
    if not results.get("api_key_set"):
        skip("No API key — skipping live extraction test")
        results["llm_extraction"] = None
        return

    try:
        from app.ai.extractor import extract_attribute

        evidence_chunks = [{
            "text": "Model X100 Technical Specification. Rated output power: "
                    "5.5 kW at 1440 RPM. Supply voltage: 415 V, 50 Hz, three phase.",
            "source_id": "test_catalog",
            "source_name": "test_catalog.pdf",
            "page": 1,
        }]

        result = extract_attribute("AC Induction Motor X100", "power", evidence_chunks)

        if result.reason_code == "EXTRACTION_FAILED":
            fail("LLM call completed but response didn't parse as valid JSON "
                 "after retry — check the prompt / model output manually")
            results["llm_extraction"] = False
        elif result.value and "5.5" in str(result.value):
            ok(f"Real extraction worked: value={result.value}, unit={result.unit}, "
               f"confidence={result.confidence}")
            ok(f"Evidence quote captured: \"{result.evidence[0].quote if result.evidence else None}\"")
            results["llm_extraction"] = True
        else:
            fail(f"Extraction ran but returned an unexpected value: {result.model_dump()}. "
                 "Review manually — the model may be reading evidence differently "
                 "than expected, which is worth knowing regardless.")
            results["llm_extraction"] = False

    except Exception as e:
        fail(f"Live LLM call raised an exception: {e}")
        results["llm_extraction"] = False


def check_real_embeddings():
    print("\n--- 3. Real sentence-transformer embeddings ---")
    try:
        from app.ai.embeddings import embed_texts

        vectors = embed_texts(["5.5 kW rated output power", "the sky is blue today"])

        if len(vectors) == 2 and len(vectors[0]) == 384:
            ok(f"Model downloaded and produced real embeddings (dim={len(vectors[0])})")

            import numpy as np
            v1, v2 = np.array(vectors[0]), np.array(vectors[1])
            similarity = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            ok(f"Similarity between unrelated sentences: {similarity:.3f} "
               f"(should be low, confirms embeddings are meaningful not random)")
            results["embeddings"] = True
        else:
            fail(f"Got embeddings but wrong shape: {len(vectors)} vectors, "
                 f"dim {len(vectors[0]) if vectors else 'n/a'}")
            results["embeddings"] = False

    except Exception as e:
        fail(f"Could not generate real embeddings: {e}. "
             "Usually means no internet access to huggingface.co on first run "
             "(model weights need to download once).")
        results["embeddings"] = False


def check_docker():
    print("\n--- 4. Docker build ---")
    try:
        subprocess.run(["docker", "--version"], capture_output=True, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        fail("Docker is not installed or not on PATH")
        results["docker"] = False
        return

    ok("Docker is installed")

    print("  Building image (this can take a minute the first time)...")
    build = subprocess.run(
        ["docker", "build", "-t", "induintel:verify", "."],
        capture_output=True, text=True
    )

    if build.returncode == 0:
        ok("Docker image built successfully")
        results["docker"] = True
    else:
        fail("Docker build failed:")
        print(build.stderr[-1500:])
        results["docker"] = False


def check_postgres():
    print("\n--- 5. PostgreSQL (optional — skip if using SQLite) ---")
    db_url = os.environ.get("DATABASE_URL", "")

    if not db_url or db_url.startswith("sqlite"):
        skip("DATABASE_URL not set to Postgres — using SQLite is fine for most cases. "
             "Set DATABASE_URL=postgresql+psycopg2://user:pass@host:5432/dbname to test Postgres.")
        results["postgres"] = None
        return

    try:
        from sqlalchemy import create_engine, text
        engine = create_engine(db_url)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        ok(f"Connected to Postgres successfully")
        results["postgres"] = True
    except Exception as e:
        fail(f"Could not connect to Postgres: {e}")
        results["postgres"] = False


def check_dashboard_manually():
    print("\n--- 6. Dashboard (manual step) ---")
    skip("Can't be automated — run `streamlit run frontend/dashboard.py`, "
         "open the browser link, and click through all 7 pages yourself.")
    results["dashboard"] = None


def print_summary():
    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)

    labels = {
        "api_key_set": "API key configured",
        "llm_extraction": "Live LLM extraction",
        "embeddings": "Real embeddings",
        "docker": "Docker build",
        "postgres": "PostgreSQL connection",
    }

    for key, label in labels.items():
        value = results.get(key)
        if value is True:
            print(f"  {GREEN}PASS{RESET}  {label}")
        elif value is False:
            print(f"  {RED}FAIL{RESET}  {label}")
        else:
            print(f"  {YELLOW}SKIP{RESET}  {label}")

    failed = [k for k, v in results.items() if v is False]
    if failed:
        print(f"\n{failed.__len__()} check(s) failed — see details above.")
        sys.exit(1)
    else:
        print("\nAll runnable checks passed.")


if __name__ == "__main__":
    check_env_file()
    check_live_llm_extraction()
    check_real_embeddings()
    check_docker()
    check_postgres()
    check_dashboard_manually()
    print_summary()
