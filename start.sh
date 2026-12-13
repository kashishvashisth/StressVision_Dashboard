#!/usr/bin/env bash
set -e

: "${PORT:=10000}"

echo "Starting StressVision Flask backend..."
gunicorn --bind 127.0.0.1:5000 --workers 1 --threads 4 --timeout 120 backend:app &
BACKEND_PID=$!

cleanup() {
    kill "$BACKEND_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "Waiting for backend health..."
python3 - <<'PY'
import time
import urllib.request

url = "http://127.0.0.1:5000/health"

for attempt in range(60):
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            if response.status == 200:
                print("Backend health check passed.")
                break
    except Exception:
        time.sleep(1)
else:
    raise SystemExit("Backend failed to start.")
PY

echo "Starting StressVision Streamlit dashboard on port $PORT..."
streamlit run app.py \
    --server.address 0.0.0.0 \
    --server.port "$PORT" \
    --server.headless true
