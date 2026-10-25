# DA3408 Assignment 4 — CPU Image Captioning Observability


## Main files

- `app.py` — Streamlit app, BLIP model loading, single/bulk logic, bounded ZIP validation, and Prometheus metrics on port `8001`.
- `requirements.txt` — Python 3.14 compatible pins, including the CPU-only PyTorch build and `psutil`.
- `prometheus/prometheus.yml` — scrapes application metrics, Node Exporter, Prometheus/Alertmanager, Blackbox Exporter, and Streamlit's HTTP health probe.
- `prometheus/alert_rules.yml` — SLO recording rules and alerts. AI-assisted PromQL rules have inline comments with the prompts used.
- `blackbox/blackbox.yml` — HTTP probe module.
- `docker-compose.yml` — Prometheus, Node Exporter, Blackbox Exporter, Grafana, Alertmanager, and a local webhook sink.
- `grafana/dashboards/ai-captioning-observability.json` — 44-panel dashboard, provisioned automatically and set to refresh every five seconds.
- `grafana/provisioning/` — datasource and dashboard provisioning.
- `alertmanager/alertmanager.yml`, `alerts/receiver.py` — route alerts to a local receiver; no external notification account is needed.
- `ai-disclosure` - mentioned the usage of ai for the project


## Model and machine fit

I used `Salesforce/blip-image-captioning-base`, a model explicitly listed in the assignment. It runs on CPU and caps PyTorch intra-op threads at four so other services can still run. The first request downloads model weights and processor files from Hugging Face; subsequent requests reuse the model loaded in this process.

# run the below commands in sequence:

## Install dependencies

python -m pip install -r requirements.txt
```

```

## Start all services

```bash
./scripts/run_all.sh
```

The script starts the Docker monitoring stack, then launches Streamlit in the foreground. Press `Ctrl+C` to stop Streamlit. Stop the containers with:

```bash
./scripts/stop_monitoring.sh
```

The Streamlit command binds to `0.0.0.0` so the Blackbox Exporter container can probe `/_stcore/health` through the Docker host gateway. This coursework app has no user authentication: run it only on a trusted local network and use your host firewall to prevent untrusted access.

To start only monitoring first:

```bash
docker compose up -d --build
docker compose ps
```

Then in a second terminal:

```bash
source .venv/bin/activate
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

## Local endpoints

| Service | URL | Notes |
|---|---|---|
| Streamlit application | <http://localhost:8501> | Single image and bulk ZIP modes |
| Application metrics | <http://localhost:8001/metrics> | Prometheus client endpoint |
| Grafana | <http://localhost:3000> | Demo credentials: `admin` / `admin` |
| Prometheus | <http://localhost:9090> | Query metrics and inspect targets/rules |
| Alertmanager | <http://localhost:9093> | View active and delivered alerts |
| Blackbox Exporter | <http://localhost:9115/metrics> | Exporter metrics; the actual `/probe` target is configured in Prometheus |
| Local alert sink | <http://localhost:5001/> | Webhook receiver health text |

Grafana automatically loads the folder `DA3408 / Observability` and dashboard `DA3408 | CPU Captioning Observability`.

## This sequence might help you with evaluating :

1. Open the Streamlit app and generate a caption from one image.
2. Prepare a ZIP with 3–5 supported images and process it in Bulk ZIP mode.
3. Open <http://localhost:9090/targets>. Verify `caption-app`, `streamlit-blackbox`, `blackbox-exporter`, `node-exporter`, `prometheus`, and `alertmanager` are `UP`.
4. Open <http://localhost:9090/rules> and confirm the recording and alert rules loaded without errors.
5. Run `./scripts/smoke_test.sh`.
6. Check <http://localhost:8001/metrics> for signals such as `caption_images_processed_total`, `caption_inference_duration_seconds_bucket`, `caption_vision_encoder_seconds_bucket`, `caption_confidence_bucket`, `caption_zip_rejected_total`, and `caption_process_rss_bytes`.
7. Check `docker compose logs -f alert-sink` to see notifications routed through Alertmanager.
8. open grafana using the credentials given above to evalute the dashboard, and also as part of required submission of the dashboard in jsn format , please go to grafana/dashboard, you will find ai-captioning-observality.json

Note : the first caption can be noticebly slower because it includes modle download and loading. Use subsequent requests to inspect warm inference latency.


## Metrics interpretation 

- **Counters** are cumulative totals. Apply `rate()` to get a per-second rate or `increase()` to get a window total.
- **Gauges** represent current/latest state, including active operations, queue depth, process RSS, model status and model-load duration.
- **Histograms** retain buckets, `_sum`, and `_count`. Use `histogram_quantile()` for p50/p95/p99 estimates. The inference histogram is what supports p95; the Summary does not calculate percentiles in the Python client.
- **Summaries** here expose `_sum` and `_count`, which supports mean calculations as `rate(metric_sum[5m]) / rate(metric_count[5m])`.
- **Confidence** is a lightweight proxy based on model token probabilities, not a calibrated probability that the caption is semantically correct. Repetition ratio catches repeated bigrams but is not a full quality metric.
- **Input brightness, aspect ratio, megapixels, and grayscale rate** are distribution-shift hints, not drift diagnoses.
- **Duplicate image tracking** hashes bytes in a bounded 1,024-image process-local window; duplicate images are measured, not silently skipped.
- **ZIP safeguards** cap compressed upload size, uncompressed data, file/member counts, per-image bytes and image pixels. Absolute paths, `..` traversal and unusually high expansion ratios are rejected. Archives are read in memory; files are not extracted to disk.
- **Metric cardinality** stays bounded for `mode`, `status`, `image_format`, `error_type`, `reason`, `phase`, and `position`. A random `client_id` label is included only to demonstrate client/session tracking for coursework; at most 32 distinct session labels are admitted and all later sessions aggregate to `client_id="other"`. Do not use unbounded user identifiers, filenames, image hashes or captions as production metric labels.
- **Optional machine metrics** such as temperature, scaling frequency, PSI and RAPL energy depend on Linux kernel support, Node Exporter collector availability, hardware, and permissions. 
## Core PromQL formulas i used for assignment

```promql
# Successful images per second by mode
sum by (mode) (rate(caption_images_processed_total{status="success"}[1m]))

# p95 CPU inference latency by mode
histogram_quantile(0.95, sum by (le, mode) (rate(caption_inference_duration_seconds_bucket{phase="warm"}[5m])))

# Mean inference latency from Summary _sum / _count
sum by (mode) (rate(caption_inference_summary_seconds_sum[5m]))
/
clamp_min(sum by (mode) (rate(caption_inference_summary_seconds_count[5m])), 1e-9)

# Application request error ratio (error and partial count as non-success)
sum(rate(caption_requests_total{status!="success"}[5m]))
/
clamp_min(sum(rate(caption_requests_total[5m])), 1e-9)

# CPU utilization as percent from host idle CPU time
100 * (1 - avg by (instance) (rate(node_cpu_seconds_total{job="node-exporter", mode="idle"}[5m])))

# Host memory utilization as percent (uses MemAvailable)
100 * (1 - node_memory_MemAvailable_bytes / node_memory_MemTotal_bytes)

# Mean token confidence proxy, aggregated across observed generations
sum(rate(caption_confidence_sum[5m]))
/
clamp_min(sum(rate(caption_confidence_count[5m])), 1e-9)
```
