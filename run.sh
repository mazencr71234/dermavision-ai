#!/usr/bin/env bash
# Start DermaVision AI; create the local environment on first run only.
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
  echo "First run: creating the project environment and installing dependencies..."
  ./setup.sh cpu
fi
source .venv/bin/activate
export PYTHONUTF8=1
export DERMA_ENABLE_UNET="${DERMA_ENABLE_UNET:-1}"
PORT="${PORT:-8000}"
python - "$PORT" <<'PYPORT'
import socket, sys
port = int(sys.argv[1])
with socket.socket() as sock:
    try:
        sock.bind(("127.0.0.1", port))
    except OSError:
        raise SystemExit(f"Port {port} is already in use. Close its process or run with PORT={port + 1} ./run.sh")
PYPORT
exec python -m uvicorn src.api.main:app --host 127.0.0.1 --port "$PORT"
