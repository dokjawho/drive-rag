#!/usr/bin/env bash
# Sets up everything on macOS or Linux and starts the server on http://127.0.0.1:8000
set -euo pipefail
cd "$(dirname "$0")"

[ -f .env ] || cp .env.example .env
value() { grep -E "^$1=" .env | tail -1 | cut -d= -f2-; }
[ -n "$(value DRIVE_FOLDER_ID)" ] || { echo "Set DRIVE_FOLDER_ID in .env first."; exit 1; }

if [ ! -d .venv ]; then
  for py in python3.13 python3.12 python3.11 python3.10 python3; do command -v "$py" >/dev/null && break; done
  "$py" -c 'import sys; sys.exit(sys.version_info < (3, 10))' || { echo "Python 3.10 or newer is needed."; exit 1; }
  "$py" -m venv .venv
fi
.venv/bin/pip install -q -r requirements.txt

command -v tesseract >/dev/null || echo "Note: Tesseract is missing, so scanned PDFs are skipped (macOS: brew install tesseract)."
if [[ "$(value LLM_BASE_URL)" == *localhost:11434* ]]; then
  if command -v ollama >/dev/null; then
    ollama show "$(value LLM_MODEL)" >/dev/null 2>&1 || ollama pull "$(value LLM_MODEL)" || echo "Note: could not get the model. Is Ollama running?"
  else
    echo "Note: Ollama is missing, so answers will be raw passages until an LLM is set in .env."
  fi
fi

[ -f secrets/service_account.json ] || .venv/bin/python -m connectors.google_auth
exec .venv/bin/uvicorn api.main:app --port 8000
