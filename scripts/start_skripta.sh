#!/usr/bin/env bash
# Skripta launcher (Linux / macOS).
# Starts the built desktop app when present, otherwise the local backend.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

for APP in "$ROOT/desktop_app/build/bin/Skripta" \
           "$ROOT/desktop_app/build/bin/Skripta.app/Contents/MacOS/Skripta"; do
    if [ -x "$APP" ]; then
        exec "$APP"
    fi
done

BACKEND="$ROOT/desktop_app/backend/api_server.py"
if [ ! -f "$BACKEND" ]; then
    echo "Backend not found: $BACKEND" >&2
    exit 1
fi

PY="${SKRIPTA_PYTHON:-}"
if [ -z "$PY" ]; then
    if [ -x "$ROOT/.venv/bin/python" ]; then PY="$ROOT/.venv/bin/python"; else PY="python3"; fi
fi

echo "Skripta backend: http://127.0.0.1:${SKRIPTA_PORT:-8795}"
exec "$PY" "$BACKEND"
