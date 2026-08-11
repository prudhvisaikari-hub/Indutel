#!/usr/bin/env python3
"""
InduIntel one-shot verification runner.
Run this after you have:
  - ANTHROPIC_API_KEY set in .env
  - Docker Desktop running

Usage:
    python scripts/verify_all.py
    python scripts/verify_all.py --skip-docker
"""
import argparse
import subprocess
import sys
import os

GREEN = "\033[92m"
RED   = "\033[91m"
YELLOW= "\033[93m"
RESET = "\033[0m"
BOLD  = "\033[1m"

def run(cmd, **kwargs):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, **kwargs)

def run_py(args, **kwargs):
    """Run a Python command using the current interpreter."""
    return subprocess.run([sys.executable] + args, capture_output=True, text=True, **kwargs)

def strip_ansi(text):
    import re
    return re.sub(r'\x1b\[[0-9;]*m', '', text)

def section(title):
    print(f"\n{BOLD}{'='*55}{RESET}")
    print(f"{BOLD}  {title}{RESET}")
    print(f"{BOLD}{'='*55}{RESET}")

results = {}

def check(name, passed, detail=""):
    results[name] = passed
    icon = f"{GREEN}PASS{RESET}" if passed else f"{RED}FAIL{RESET}"
    print(f"  [{icon}] {name}" + (f"\n         {detail}" if detail else ""))

parser = argparse.ArgumentParser()
parser.add_argument("--skip-docker", action="store_true")
args = parser.parse_args()

# ── 1. Unit tests ─────────────────────────────────────────────────────────────
section("1. Unit Tests (pytest)")
r = run_py(["-m", "pytest", "tests/", "-v", "--tb=short"])
passed = r.returncode == 0
lines = (r.stdout + r.stderr).splitlines()
summary = next((l for l in reversed(lines) if "passed" in l or "failed" in l), "")
check("pytest tests/", passed, summary.strip())
if not passed:
    print((r.stdout + r.stderr)[-2000:])

# ── 2. Verify setup ────────────────────────────────────────────────────────────
section("2. verify_setup.py (embeddings, LLM, Docker, Postgres)")
r = run("python scripts/verify_setup.py")
# parse individual results from output
output = strip_ansi(r.stdout + r.stderr)
for line in output.splitlines():
    if "[PASS]" in line:
        check(line.replace("[PASS]", "").strip(), True)
    elif "[FAIL]" in line:
        check(line.replace("[FAIL]", "").strip(), False)
    elif "[SKIP]" in line:
        label = line.replace("[SKIP]", "").strip()
        results[label] = None
        print(f"  [{YELLOW}SKIP{RESET}] {label}")

# ── 3. Live API flow ───────────────────────────────────────────────────────────
section("3. Live API Flow (requires uvicorn running on :8000)")
import requests as req

try:
    r = req.get("http://127.0.0.1:8000/health", timeout=3)
    check("GET /health", r.ok and r.json().get("status") == "healthy", r.text)

    # Upload + ingest
    with open("data/raw/products.csv", "rb") as f:
        req.post("http://127.0.0.1:8000/documents/upload",
                 files={"file": ("products.csv", f, "text/csv")})
    r = req.post("http://127.0.0.1:8000/products/ingest", params={"filename": "products.csv"})
    check("POST /products/ingest", r.ok and r.json().get("count", 0) >= 3,
          f"count={r.json().get('count')}" if r.ok else r.text)

    # Export
    r = req.get("http://127.0.0.1:8000/exports/json")
    check("GET /exports/json", r.ok and r.json().get("count", 0) > 0,
          str(r.json()) if r.ok else r.text)
except Exception as e:
    check("API reachable", False, f"Start server first: uvicorn app.main:app -- {e}")

# ── 4. Docker ─────────────────────────────────────────────────────────────────
if not args.skip_docker:
    section("4. Docker Build + Compose")
    r = run("docker --version")
    if r.returncode != 0:
        check("Docker installed", False, "Install Docker Desktop then re-run")
    else:
        check("Docker installed", True, r.stdout.strip())
        r = run("docker compose build --quiet")
        check("docker compose build", r.returncode == 0,
              r.stderr[-300:] if r.returncode != 0 else "image built")
        if r.returncode == 0:
            r = run('docker compose up -d && timeout /t 8 /nobreak >nul && '
                    'curl -sf http://localhost:8000/health && docker compose down')
            check("docker compose /health", r.returncode == 0,
                  r.stdout.strip() if r.returncode == 0 else r.stderr[-300:])
else:
    print(f"\n  {YELLOW}[SKIP]{RESET} Docker checks (--skip-docker)")

# ── Summary ───────────────────────────────────────────────────────────────────
section("FINAL SUMMARY")
for name, val in results.items():
    if val is True:
        print(f"  {GREEN}PASS{RESET}  {name}")
    elif val is False:
        print(f"  {RED}FAIL{RESET}  {name}")
    else:
        print(f"  {YELLOW}SKIP{RESET}  {name}")

failed = [k for k, v in results.items() if v is False]
if failed:
    print(f"\n{RED}{len(failed)} check(s) failed.{RESET}")
    sys.exit(1)
else:
    skipped = sum(1 for v in results.values() if v is None)
    print(f"\n{GREEN}All runnable checks passed.{RESET}" +
          (f" ({skipped} skipped — need API key / Docker / Postgres)" if skipped else ""))
