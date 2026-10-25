#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

command -v docker >/dev/null 2>&1 || { echo "Docker is required but was not found." >&2; exit 1; }
docker compose up -d --build
echo "Monitoring stack started. Grafana: http://localhost:3000 (admin/admin)"
echo "Prometheus: http://localhost:9090 | App metrics: http://localhost:8001/metrics"
echo "Starting Streamlit on http://localhost:8501 (Ctrl+C stops the app; run docker compose down to stop monitoring)."
exec python -m streamlit run app.py \ --server.port 8501 \ --server.fileWatcherType none
