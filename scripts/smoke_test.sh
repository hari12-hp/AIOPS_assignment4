#!/usr/bin/env bash
set -euo pipefail

printf '\n== App metrics endpoint ==\n'
curl -fsS http://localhost:8001/metrics | grep -E '^(caption_(requests|images_processed|inference_duration_seconds|vision_encoder_seconds|decoder_seconds|confidence|zip_rejected|process_rss_bytes)|python_info|process_resident_memory_bytes)' | head -n 45 || true

printf '\n== Prometheus readiness ==\n'
curl -fsS http://localhost:9090/-/ready

printf '\n== Grafana health ==\n'
curl -fsS http://localhost:3000/api/health

printf '\n== Blackbox Exporter health ==\n'
curl -fsS http://localhost:9115/-/healthy

printf '\n== Streamlit synthetic probe in Prometheus ==\n'
curl -fsS --get --data-urlencode 'query=probe_success{job="streamlit-blackbox"}' http://localhost:9090/api/v1/query

printf '\n\nOpen http://localhost:9090/targets and verify caption-app, streamlit-blackbox, blackbox-exporter, node-exporter, prometheus, and alertmanager are UP. Then open http://localhost:9090/rules to check rule evaluation.\n'
