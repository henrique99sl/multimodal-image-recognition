#!/usr/bin/env bash
# Demonstrations with Qwen: share the app running on this Mac through a temporary public address.
# Read-only, without an admin key, and only while this window is open (Ctrl+C stops both).
#   brew install cloudflared    (free, no account needed)
set -euo pipefail
cd "$(dirname "$0")/.."
command -v cloudflared >/dev/null || { echo "Install it first: brew install cloudflared" >&2; exit 2; }
PORT="${PORT:-8123}"
if curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$PORT"; then echo "Port $PORT is taken" >&2; exit 2; fi
READ_ONLY=true PUBLIC_SITE=true TRUST_PROXY=true ADMIN_API_KEY="" RATE_LIMIT_PER_MINUTE=6 \
  DATABASE_URL="" VISION_BACKEND=ollama VISION_FALLBACK="" GEMINI_API_KEY="" \
  .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port "$PORT" --no-proxy-headers &
app=$!
trap 'kill "$app" 2>/dev/null || true' EXIT
for _ in $(seq 1 30); do curl -fs "http://127.0.0.1:$PORT/livez" >/dev/null && break; sleep 1; done
kill -0 "$app"
cloudflared tunnel --url "http://127.0.0.1:$PORT" --no-autoupdate
