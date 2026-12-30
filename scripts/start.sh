#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [ ! -d ".venv" ]; then
  echo "Creating .venv..."
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    .venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
  fi
  .venv/bin/pip install -r requirements.txt
fi

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

echo "Starting IBVAP dashboard on http://127.0.0.1:${PORT} (bind ${HOST})"
exec .venv/bin/python -m uvicorn backend.app.main:app --host "${HOST}" --port "${PORT}"
