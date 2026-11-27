#!/usr/bin/env bash
# Starts the API against a throwaway database and checks the probes.
# Usage (from anywhere): scripts/smoke.sh
set -euo pipefail

cd "$(dirname "$0")/../backend"

ROOT="$(mktemp -d)"
PORT="${PORT:-8123}"
PID=""
cleanup() {
  if [ -n "$PID" ]; then kill "$PID" 2>/dev/null || true; fi
  rm -rf "$ROOT"
}
trap cleanup EXIT

export DATA_DIR="$ROOT/data"
export DATABASE_URL="sqlite+aiosqlite:///$ROOT/app.db"
export CHROMA_MODE=persistent
export WORKER_ENABLED=false
export ENVIRONMENT=development
unset OPENAI_API_KEY GOOGLE_API_KEY || true

mkdir -p "$DATA_DIR"

echo "Applying migrations..."
../.venv/bin/alembic upgrade head >/dev/null

echo "Starting API on :$PORT..."
../.venv/bin/uvicorn app.main:app --port "$PORT" --log-level warning >"$ROOT/uvicorn.log" 2>&1 &
PID=$!

for _ in $(seq 1 60); do
  if curl -fsS "http://127.0.0.1:$PORT/api/v1/health" >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

echo -n "health: "
curl -fsS "http://127.0.0.1:$PORT/api/v1/health"
echo

echo -n "ready:  "
curl -s -o "$ROOT/ready.json" -w "%{http_code} " "http://127.0.0.1:$PORT/api/v1/ready"
cat "$ROOT/ready.json"
echo

echo -n "root:   "
curl -fsS "http://127.0.0.1:$PORT/"
echo

if ! curl -fsS "http://127.0.0.1:$PORT/api/v1/health" >/dev/null; then
  echo "Server did not become healthy. Log:"
  cat "$ROOT/uvicorn.log"
  exit 1
fi

echo "Smoke test passed."
