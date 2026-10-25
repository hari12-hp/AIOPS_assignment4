"""CPU-only BLIP image-captioning app with application and ML observability."""
from __future__ import annotations

import csv
import hashlib
import io
import os
import re
import threading
import time
import uuid
import zipfile
from collections import deque
from pathlib import Path, PurePosixPath
from typing import Any

import psutil
import streamlit as st
import torch
import transformers
from PIL import Image, ImageOps, ImageStat, UnidentifiedImageError
from prometheus_client import Counter, Gauge, Histogram, Summary, start_http_server

APP_TITLE = "CPU Image Captioning"
MODEL_ID = os.getenv("CAPTION_MODEL_ID", "Salesforce/blip-image-captioning-base")
MODEL_NAME = os.getenv("CAPTION_MODEL_NAME", "blip_base")[:40]
METRICS_PORT = int(os.getenv("METRICS_PORT", "8001"))
MAX_CONCURRENT_INFERENCES = max(1, int(os.getenv("CAPTION_MAX_CONCURRENT_INFERENCES", "1")))
MAX_IMAGES_PER_ZIP = int(os.getenv("MAX_IMAGES_PER_ZIP", "50"))
MAX_ARCHIVE_ENTRIES = int(os.getenv("MAX_ARCHIVE_ENTRIES", "200"))
MAX_ZIP_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_ZIP_UNCOMPRESSED_BYTES = 100 * 1024 * 1024
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
MAX_ZIP_EXPANSION_RATIO = 100.0
MAX_SEEN_HASHES = 1024
MAX_TRACKED_SESSIONS = 5000
MAX_METRIC_CLIENT_LABELS = 32
ACTIVE_SESSION_TTL_SECONDS = 10 * 60
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
POSITION_BUCKETS = ("first", "early", "middle", "late")

st.set_page_config(page_title=APP_TITLE, page_icon="🖼️", layout="wide")


class ZipRejectedError(ValueError):
    """A bounded, classified ZIP validation failure."""


class CaptioningModelLoadError(RuntimeError):
    """Raised when the local image-captioning model cannot be loaded."""


def metric_histogram(name: str, help_text: str, labels: tuple[str, ...] = (), buckets: tuple[float, ...] = ()):
    kwargs: dict[str, Any] = {"labelnames": labels}
    if buckets:
        kwargs["buckets"] = buckets
    return Histogram(name, help_text, **kwargs)


@st.cache_resource(show_spinner=False)
def get_metrics() -> tuple[dict[str, Any], Any, Any, dict[str, Any]]:
    """Initialize one metrics server and shared runtime state across Streamlit reruns."""
    latency_buckets = (0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 12, 15, 20, 30, 60, 120, 300)
    metrics: dict[str, Any] = {
        # Request / workload counters. client_id is a random session token for coursework demos.
        "requests": Counter("caption_requests", "Upload operations by mode, outcome, and demo session.", ["mode", "status", "client_id"]),
        "images": Counter("caption_images_processed", "Per-image processing outcomes.", ["mode", "status", "image_format"]),
        "errors": Counter("caption_errors", "Failures classified into a bounded set of error types.", ["mode", "error_type"]),
        "bulk_jobs": Counter("caption_bulk_jobs", "ZIP jobs by final outcome.", ["status"]),
        "files_skipped": Counter("caption_bulk_files_skipped", "Skipped ZIP members by bounded reason.", ["reason"]),
        "zip_rejected": Counter("caption_zip_rejected", "Rejected ZIP archives by bounded security/size reason.", ["reason"]),
        "input_bytes": Counter("caption_input_bytes", "Compressed/single upload bytes received by the app.", ["mode"]),
        "image_input_bytes": Counter("caption_image_input_bytes", "Decoded image payload bytes processed.", ["mode"]),
        "generated_tokens": Counter("caption_generated_tokens", "Generated caption tokens by mode and model.", ["mode", "model"]),
        "empty_captions": Counter("caption_empty_captions", "Model generations that decode to an empty caption.", ["model"]),
        "short_captions": Counter("caption_short_captions", "Captions with three or fewer whitespace-delimited words.", ["model"]),
        "duplicate_inputs": Counter("caption_duplicate_inputs", "Input image hashes seen again in the bounded process-local window.", ["mode"]),
        "sessions": Counter("caption_sessions", "New Streamlit session tokens observed by this process."),
        "script_runs": Counter("caption_script_runs", "Streamlit script executions; reruns are included."),
        "model_loads": Counter("caption_model_loads", "Model load requests, classified as cold load or in-process cache hit.", ["model", "source"]),
        "model_load_failures": Counter("caption_model_load_failures", "Failed model load attempts.", ["model"]),
        "grayscale": Counter("caption_input_is_grayscale", "Uploaded image files detected as grayscale.", ["mode"]),

        # Live state gauges.
        "active_requests": Gauge("caption_active_requests", "Current user operations in progress.", ["mode"]),
        "active_inferences": Gauge("caption_active_inferences", "Current model generations inside the inference semaphore."),
        "model_loaded": Gauge("caption_model_loaded", "1 when the configured model has loaded successfully.", ["model"]),
        "last_success": Gauge("caption_last_success_unixtime", "Unix timestamp of the last successfully generated caption."),
        "last_request": Gauge("caption_last_request_timestamp_seconds", "Unix timestamp of the last upload operation by mode.", ["mode"]),
        "bulk_remaining": Gauge("caption_bulk_queue_remaining_images", "Images remaining in the most recently updated ZIP job."),
        "bulk_progress": Gauge("caption_bulk_progress_ratio", "Progress of the most recently updated ZIP job, from 0 to 1."),
        "last_batch_throughput": Gauge("caption_last_batch_throughput_images_per_second", "Successful images divided by elapsed time for the latest ZIP job."),
        "model_load_seconds_gauge": Gauge("caption_model_load_seconds", "Duration of the latest cold model load.", ["model"]),
        "model_load_summary": Summary("caption_model_load_summary_seconds", "Cold model load time summary; exposes _sum and _count.", ["model"]),
        "model_memory_bytes": Gauge("caption_model_memory_bytes", "Process RSS increase during the latest cold model load.", ["model"]),
        "process_rss_bytes": Gauge("caption_process_rss_bytes", "Current Python application resident memory size."),
        "process_cpu_percent": Gauge("caption_process_cpu_percent", "Latest psutil CPU percentage for the Python process; may exceed 100 on multi-core use."),
        "process_threads": Gauge("caption_process_threads", "Current OS thread count for the Python process."),
        "process_open_fds": Gauge("caption_process_open_fds", "Current number of open file descriptors where supported."),
        "torch_threads": Gauge("caption_torch_num_threads", "Configured PyTorch intra-op CPU thread count."),
        "active_sessions": Gauge("caption_active_sessions", "Estimated sessions seen within the last ten minutes."),
        "build_info": Gauge("caption_build_info", "Constant-one build/model metadata labels.", ["model_name", "device", "torch_version", "transformers_version"]),

        # Latency, work, input drift, and output proxy histograms.
        "inference_hist": metric_histogram("caption_inference_duration_seconds", "Wall time inside model.generate(), excluding image preprocessing.", ("mode", "model", "phase"), latency_buckets),
        "inference_summary": Summary("caption_inference_summary_seconds", "Inference wall-time summary; exposes _sum and _count.", ["mode", "model"]),
        "request_hist": metric_histogram("caption_request_duration_seconds", "End-to-end upload operation duration, including model load if cold.", ("mode", "status"), latency_buckets),
        "request_summary": Summary("caption_request_summary_seconds", "End-to-end upload operation summary; exposes _sum and _count.", ["mode", "status"]),
        "queue_wait": metric_histogram("caption_queue_wait_seconds", "Wait time to acquire the CPU inference semaphore.", ("mode",), (0.0005, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30)),
        "vision_encoder": metric_histogram("caption_vision_encoder_seconds", "Accumulated BLIP vision encoder forward time per generated image.", ("mode", "model", "phase"), latency_buckets),
        "decoder": metric_histogram("caption_decoder_seconds", "Accumulated BLIP text decoder forward time per generated image.", ("mode", "model", "phase"), latency_buckets),
        "time_per_token": metric_histogram("caption_time_per_output_token_seconds", "Inference wall time divided by decoded caption token count.", ("mode", "model"), (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5)),
        "tokens_per_second": metric_histogram("caption_tokens_per_second", "Decoded tokens per model-generation second.", ("mode", "model"), (0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64)),
        "preprocessing": metric_histogram("caption_preprocessing_seconds", "Image processor time before model generation.", ("mode",), (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5)),
        "zip_extraction": metric_histogram("caption_zip_extraction_seconds", "Time to read/decompress one image member from an in-memory ZIP.", (), (0.0005, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5)),
        "bulk_batch_duration": metric_histogram("caption_bulk_batch_duration_seconds", "End-to-end duration for one ZIP operation.", (), (1, 2, 5, 10, 20, 30, 60, 120, 300, 600)),
        "batch_size": metric_histogram("caption_bulk_batch_size_images", "Number of supported image entries in one accepted ZIP.", (), (1, 2, 5, 10, 20, 30, 40, 50)),
        "image_size": metric_histogram("caption_image_size_bytes", "Size in bytes of each image payload.", ("mode",), (1024, 10_240, 50_000, 100_000, 250_000, 500_000, 1_000_000, 2_000_000, 5_000_000, 10_000_000, 20_000_000)),
        "image_megapixels": metric_histogram("caption_image_megapixels", "Decoded image area in megapixels.", ("mode",), (0.1, 0.25, 0.5, 1, 2, 3, 5, 10, 20, 40)),
        "brightness": metric_histogram("caption_input_brightness", "Mean grayscale image brightness normalized to the 0-to-1 range.", ("mode",), (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)),
        "aspect_ratio": metric_histogram("caption_input_aspect_ratio", "Image width divided by image height.", ("mode",), (0.1, 0.25, 0.5, 0.75, 1, 1.33, 1.5, 2, 3, 4, 6, 10)),
        "caption_length": metric_histogram("caption_length_tokens", "Number of non-special tokenizer tokens in each caption.", ("model",), (1, 2, 3, 4, 5, 8, 12, 16, 24, 32, 48, 64)),
        "cpu_seconds": metric_histogram("caption_cpu_seconds_per_image", "Process CPU time spent inside model generation per image.", ("mode",), (0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 10, 20, 60, 120, 300)),
        "cpu_efficiency": metric_histogram("caption_cpu_efficiency_ratio", "Process CPU seconds divided by model-generation wall seconds; multicore values can exceed 1.", ("mode",), (0.25, 0.5, 1, 2, 4, 8, 16)),
        "confidence": metric_histogram("caption_confidence", "Mean probability assigned to generated token IDs; a proxy, not calibrated quality.", ("mode", "model"), (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)),
        "repetition": metric_histogram("caption_repetition_ratio", "Repeated bigram fraction; 0 is no repeated bigrams, 1 is fully repeated bigrams.", ("model",), (0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0)),
        "zip_ratio": metric_histogram("caption_zip_compression_ratio", "Total uncompressed ZIP bytes divided by uploaded ZIP bytes.", (), (0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.5, 2, 5, 10, 20, 50, 100, 250)),
        "bulk_item_duration": metric_histogram("caption_bulk_item_duration_seconds", "Per-item ZIP read, decode, and caption latency by coarse batch position.", ("position",), latency_buckets),
        "upload_bytes_summary": Summary("caption_upload_bytes", "Upload size in bytes (single image or compressed ZIP); exposes _sum and _count.", ["mode"]),
        "image_bytes_summary": Summary("caption_image_bytes_summary", "Uncompressed image payload size; exposes _sum and _count.", ["mode"]),
        "zip_bytes_summary": Summary("caption_zip_bytes_summary", "Compressed ZIP upload size; exposes _sum and _count."),
        "batch_size_summary": Summary("caption_bulk_images_per_zip_summary", "Accepted image count per ZIP; exposes _sum and _count."),
    }

    runtime: dict[str, Any] = {
        "model_components": None,
        "model_lock": threading.Lock(),
        "inference_semaphore": threading.BoundedSemaphore(MAX_CONCURRENT_INFERENCES),
        "stage_local": threading.local(),
        "completed_inferences": 0,
        "seen_hashes": deque(),
        "seen_hash_set": set(),
        "seen_lock": threading.Lock(),
        "sessions_last_seen": {},
        "known_session_order": deque(),
        "known_session_set": set(),
        "sessions_lock": threading.Lock(),
        # Cap distinct client_id label values to prevent unbounded Prometheus cardinality.
        "metric_client_ids": set(),
        "metric_client_lock": threading.Lock(),
        "process": psutil.Process(os.getpid()),
        "model_ready": False,
    }

    for mode in ("single", "bulk"):
        metrics["active_requests"].labels(mode=mode).set(0)
        metrics["last_request"].labels(mode=mode).set(0)
    metrics["model_loaded"].labels(model=MODEL_NAME).set(0)
    metrics["bulk_remaining"].set(0)
    metrics["bulk_progress"].set(0)
    metrics["active_inferences"].set(0)
    metrics["active_sessions"].set(0)
    metrics["last_success"].set(0)
    metrics["last_batch_throughput"].set(0)
    metrics["model_load_seconds_gauge"].labels(model=MODEL_NAME).set(0)
    metrics["model_memory_bytes"].labels(model=MODEL_NAME).set(0)
    metrics["build_info"].labels(
        model_name=MODEL_NAME,
        device="cpu",
        torch_version=str(torch.__version__),
        transformers_version=str(transformers.__version__),
    ).set(1)

    server, thread = start_http_server(METRICS_PORT, addr="0.0.0.0")
    return metrics, server, thread, runtime


METRICS, _METRICS_SERVER, _METRICS_THREAD, RUNTIME = get_metrics()
METRICS["script_runs"].inc()


def update_process_metrics() -> None:
    """Refresh app-process gauges; Node Exporter provides continuously sampled host metrics."""
    process = RUNTIME["process"]
    try:
        METRICS["process_rss_bytes"].set(process.memory_info().rss)
        METRICS["process_cpu_percent"].set(process.cpu_percent(interval=None))
        METRICS["process_threads"].set(process.num_threads())
        if hasattr(process, "num_fds"):
            METRICS["process_open_fds"].set(process.num_fds())
        METRICS["torch_threads"].set(torch.get_num_threads())
    except (psutil.Error, OSError):
        # Host/system metrics remain available through Node Exporter if a process gauge is unavailable.
        return


def add_model_stage_hooks(model: Any) -> None:
    """Accumulate BLIP vision encoder and text decoder forward durations per generation."""
    stage_local = RUNTIME["stage_local"]

    def pre_hook(stage: str):
        def before(_module: Any, _inputs: Any) -> None:
            starts = getattr(stage_local, "starts", None)
            if starts is None:
                starts = {"vision_encoder": [], "decoder": []}
                stage_local.starts = starts
            starts[stage].append(time.perf_counter())
        return before

    def post_hook(stage: str):
        def after(_module: Any, _inputs: Any, _output: Any) -> None:
            starts = getattr(stage_local, "starts", {})
            if not starts.get(stage):
                return
            elapsed = time.perf_counter() - starts[stage].pop()
            context = getattr(stage_local, "context", None)
            if context is not None:
                context["stage_totals"][stage] += elapsed
        return after

    if getattr(model, "vision_model", None) is not None:
        model.vision_model.register_forward_pre_hook(pre_hook("vision_encoder"))
        model.vision_model.register_forward_hook(post_hook("vision_encoder"))
    if getattr(model, "text_decoder", None) is not None:
        model.text_decoder.register_forward_pre_hook(pre_hook("decoder"))
        model.text_decoder.register_forward_hook(post_hook("decoder"))


def get_model_components() -> tuple[Any, Any]:
    """Load BLIP once per Streamlit process, place it on CPU, and record cold-load cost."""
    with RUNTIME["model_lock"]:
        existing = RUNTIME["model_components"]
        if existing is not None:
            METRICS["model_loads"].labels(model=MODEL_NAME, source="cache_hit").inc()
            return existing

        METRICS["model_loads"].labels(model=MODEL_NAME, source="cold").inc()
        before_rss = RUNTIME["process"].memory_info().rss
        started = time.perf_counter()
        try:
            # Cap inference threads to preserve CPU for the OS, Prometheus and Grafana.
            torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
            try:
                torch.set_num_interop_threads(2)
            except RuntimeError:
                # PyTorch permits this setting only before inter-op work starts.
                pass

            from transformers import BlipForConditionalGeneration, BlipProcessor

            processor = BlipProcessor.from_pretrained(MODEL_ID)
            model = BlipForConditionalGeneration.from_pretrained(MODEL_ID)
            model.to(torch.device("cpu"))
            model.eval()
            add_model_stage_hooks(model)
            components = (processor, model)
            RUNTIME["model_components"] = components
            RUNTIME["model_ready"] = True
            METRICS["model_loaded"].labels(model=MODEL_NAME).set(1)
            return components
        except Exception as exc:
            RUNTIME["model_ready"] = False
            METRICS["model_loaded"].labels(model=MODEL_NAME).set(0)
            METRICS["model_load_failures"].labels(model=MODEL_NAME).inc()
            raise CaptioningModelLoadError(
                "The BLIP model could not be loaded. Check the dependency installation and Hugging Face connectivity."
            ) from exc
        finally:
            elapsed = time.perf_counter() - started
            METRICS["model_load_seconds_gauge"].labels(model=MODEL_NAME).set(elapsed)
            METRICS["model_memory_bytes"].labels(model=MODEL_NAME).set(
                max(0, RUNTIME["process"].memory_info().rss - before_rss)
            )
            METRICS["model_load_summary"].labels(model=MODEL_NAME).observe(elapsed)
            update_process_metrics()


def normalize_image_format(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return "jpg"
    if suffix == ".png":
        return "png"
    if suffix == ".webp":
        return "webp"
    if suffix == ".bmp":
        return "bmp"
    if suffix in {".tif", ".tiff"}:
        return "tiff"
    return "other"


def decode_image(data: bytes) -> Image.Image:
    """Validate/decode an image without writing uploaded bytes to disk."""
    if not data:
        raise ValueError("The image file is empty.")
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"Image is larger than the {MAX_IMAGE_BYTES // (1024 * 1024)} MiB limit.")
    with Image.open(io.BytesIO(data)) as check_image:
        check_image.verify()
    with Image.open(io.BytesIO(data)) as source:
        if source.width * source.height > MAX_IMAGE_PIXELS:
            raise ValueError(f"Image exceeds the {MAX_IMAGE_PIXELS:,}-pixel safety limit.")
        source_mode = source.mode
        was_grayscale = source_mode in {"1", "L", "LA", "I", "I;16", "F"}
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.info["caption_source_mode"] = source_mode
        image.info["caption_was_grayscale"] = was_grayscale
    return image


def position_bucket(index: int, total: int) -> str:
    if total <= 1 or index == 1:
        return "first"
    fraction = index / total
    if fraction <= 0.33:
        return "early"
    if fraction <= 0.66:
        return "middle"
    return "late"


def check_duplicate(data: bytes, mode: str) -> None:
    digest = hashlib.sha256(data).hexdigest()
    with RUNTIME["seen_lock"]:
        if digest in RUNTIME["seen_hash_set"]:
            METRICS["duplicate_inputs"].labels(mode=mode).inc()
            return
        if len(RUNTIME["seen_hashes"]) >= MAX_SEEN_HASHES:
            oldest = RUNTIME["seen_hashes"].popleft()
            RUNTIME["seen_hash_set"].discard(oldest)
        RUNTIME["seen_hashes"].append(digest)
        RUNTIME["seen_hash_set"].add(digest)


def caption_repetition_ratio(caption: str) -> float:
    words = [word.strip(".,!?;:'\"()[]{}").lower() for word in caption.split()]
    bigrams = list(zip(words, words[1:]))
    if not bigrams:
        return 0.0
    return (len(bigrams) - len(set(bigrams))) / len(bigrams)


def error_label(exc: Exception) -> str:
    """Map exceptions into bounded categories; never use raw messages as metric labels."""
    if isinstance(exc, ZipRejectedError):
        return "zip_rejected"
    if isinstance(exc, zipfile.BadZipFile):
        return "bad_zip"
    if isinstance(exc, CaptioningModelLoadError):
        return "model_error"
    if isinstance(exc, (UnidentifiedImageError, Image.DecompressionBombError, OSError)):
        return "invalid_image"
    if isinstance(exc, ValueError):
        return "invalid_input"
    if isinstance(exc, ImportError):
        return "dependency_error"
    if isinstance(exc, TimeoutError):
        return "timeout"
    return "inference_error"


def record_image_error(mode: str, exc: Exception, image_format: str) -> None:
    METRICS["images"].labels(mode=mode, status="error", image_format=image_format).inc()
    METRICS["errors"].labels(mode=mode, error_type=error_label(exc)).inc()


def reject_zip(reason: str, message: str) -> None:
    allowed = {"zip_bomb", "path_traversal", "too_many_files", "too_large", "bad_zip", "no_images"}
    safe_reason = reason if reason in allowed else "too_large"
    METRICS["zip_rejected"].labels(reason=safe_reason).inc()
    raise ZipRejectedError(message)


def validate_zip_path(filename: str) -> bool:
    """Return false for absolute paths, drive paths, or any parent traversal segment."""
    normalized = filename.replace("\\", "/")
    path = PurePosixPath(normalized)
    if path.is_absolute() or any(part == ".." for part in path.parts):
        return False
    if re.match(r"^[A-Za-z]:", normalized):
        return False
    return True


def observe_image_features(image: Image.Image, data: bytes, mode: str) -> None:
    width, height = image.size
    megapixels = (width * height) / 1_000_000
    brightness = ImageStat.Stat(image.convert("L")).mean[0] / 255.0
    aspect_ratio = width / max(height, 1)
    METRICS["image_size"].labels(mode=mode).observe(len(data))
    METRICS["image_megapixels"].labels(mode=mode).observe(megapixels)
    METRICS["brightness"].labels(mode=mode).observe(brightness)
    METRICS["aspect_ratio"].labels(mode=mode).observe(aspect_ratio)
    METRICS["image_input_bytes"].labels(mode=mode).inc(len(data))
    METRICS["image_bytes_summary"].labels(mode=mode).observe(len(data))
    if image.info.get("caption_was_grayscale", False):
        METRICS["grayscale"].labels(mode=mode).inc()
    check_duplicate(data, mode)


def token_confidence(output: Any, torch_module: Any) -> float | None:
    scores = getattr(output, "scores", None)
    sequences = getattr(output, "sequences", None)
    if not scores or sequences is None:
        return None
    generated_ids = sequences[0, -len(scores):]
    probabilities: list[float] = []
    for logits, token_id in zip(scores, generated_ids):
        probs = torch_module.softmax(logits[0].float(), dim=-1)
        probabilities.append(float(probs[int(token_id)].item()))
    return sum(probabilities) / len(probabilities) if probabilities else None


def generate_caption(
    image: Image.Image,
    mode: str,
    image_bytes: bytes,
) -> str:
    processor, model = get_model_components()
    observe_image_features(image, image_bytes, mode)

    # A single inference slot is intentional: CPU contention is measured rather than hidden.
    wait_started = time.perf_counter()
    RUNTIME["inference_semaphore"].acquire()
    queue_wait = time.perf_counter() - wait_started
    METRICS["queue_wait"].labels(mode=mode).observe(queue_wait)
    METRICS["active_inferences"].inc()

    phase = "cold" if RUNTIME["completed_inferences"] == 0 else "warm"
    try:
        update_process_metrics()
        preprocess_started = time.perf_counter()
        inputs = processor(images=image, return_tensors="pt")
        METRICS["preprocessing"].labels(mode=mode).observe(time.perf_counter() - preprocess_started)

        stage_context = {"mode": mode, "model": MODEL_NAME, "phase": phase, "stage_totals": {"vision_encoder": 0.0, "decoder": 0.0}}
        stage_local = RUNTIME["stage_local"]
        stage_local.context = stage_context
        generation_started = time.perf_counter()
        cpu_started = time.process_time()
        output = None
        try:
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=32,
                    num_beams=1,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
        finally:
            generation_seconds = time.perf_counter() - generation_started
            cpu_seconds = time.process_time() - cpu_started
            METRICS["inference_hist"].labels(mode=mode, model=MODEL_NAME, phase=phase).observe(generation_seconds)
            METRICS["inference_summary"].labels(mode=mode, model=MODEL_NAME).observe(generation_seconds)
            METRICS["cpu_seconds"].labels(mode=mode).observe(cpu_seconds)
            METRICS["cpu_efficiency"].labels(mode=mode).observe(cpu_seconds / max(generation_seconds, 1e-9))
            for stage, metric_key in (("vision_encoder", "vision_encoder"), ("decoder", "decoder")):
                elapsed = stage_context["stage_totals"][stage]
                if elapsed > 0:
                    METRICS[metric_key].labels(mode=mode, model=MODEL_NAME, phase=phase).observe(elapsed)
            if hasattr(stage_local, "context"):
                del stage_local.context

        if output is None:
            raise RuntimeError("Model generation returned no output.")
        caption = processor.decode(output.sequences[0], skip_special_tokens=True).strip()
        if not caption:
            METRICS["empty_captions"].labels(model=MODEL_NAME).inc()
            METRICS["caption_length"].labels(model=MODEL_NAME).observe(0)
            METRICS["short_captions"].labels(model=MODEL_NAME).inc()
            raise RuntimeError("The model returned an empty caption.")

        try:
            token_count = len(processor.tokenizer.encode(caption, add_special_tokens=False))
        except Exception:
            token_count = len(caption.split())
        METRICS["generated_tokens"].labels(mode=mode, model=MODEL_NAME).inc(token_count)
        METRICS["caption_length"].labels(model=MODEL_NAME).observe(token_count)
        METRICS["time_per_token"].labels(mode=mode, model=MODEL_NAME).observe(generation_seconds / max(token_count, 1))
        METRICS["tokens_per_second"].labels(mode=mode, model=MODEL_NAME).observe(token_count / max(generation_seconds, 1e-9))
        confidence = token_confidence(output, torch)
        if confidence is not None:
            METRICS["confidence"].labels(mode=mode, model=MODEL_NAME).observe(confidence)
        METRICS["repetition"].labels(model=MODEL_NAME).observe(caption_repetition_ratio(caption))
        if token_count <= 3:
            METRICS["short_captions"].labels(model=MODEL_NAME).inc()
        RUNTIME["completed_inferences"] += 1
        update_process_metrics()
        return caption
    finally:
        METRICS["active_inferences"].dec()
        RUNTIME["inference_semaphore"].release()
        update_process_metrics()


def ensure_client_id() -> str:
    if "client_id" not in st.session_state:
        st.session_state.client_id = uuid.uuid4().hex[:8]
    return st.session_state.client_id


def metric_client_label(client_id: str) -> str:
    """Keep client_id useful for a small demo while bounding label cardinality."""
    with RUNTIME["metric_client_lock"]:
        tracked = RUNTIME["metric_client_ids"]
        if client_id in tracked:
            return client_id
        if len(tracked) < MAX_METRIC_CLIENT_LABELS:
            tracked.add(client_id)
            return client_id
        return "other"


def touch_session(client_id: str) -> None:
    now = time.monotonic()
    with RUNTIME["sessions_lock"]:
        if client_id not in RUNTIME["known_session_set"]:
            RUNTIME["known_session_set"].add(client_id)
            RUNTIME["known_session_order"].append(client_id)
            METRICS["sessions"].inc()
            while len(RUNTIME["known_session_order"]) > MAX_TRACKED_SESSIONS:
                oldest = RUNTIME["known_session_order"].popleft()
                RUNTIME["known_session_set"].discard(oldest)
        RUNTIME["sessions_last_seen"][client_id] = now
        expiry = now - ACTIVE_SESSION_TTL_SECONDS
        stale = [sid for sid, seen in RUNTIME["sessions_last_seen"].items() if seen < expiry]
        for sid in stale:
            RUNTIME["sessions_last_seen"].pop(sid, None)
        METRICS["active_sessions"].set(len(RUNTIME["sessions_last_seen"]))


def start_request(mode: str, client_id: str, upload_size_bytes: int) -> float:
    METRICS["active_requests"].labels(mode=mode).inc()
    METRICS["last_request"].labels(mode=mode).set(time.time())
    METRICS["input_bytes"].labels(mode=mode).inc(upload_size_bytes)
    METRICS["upload_bytes_summary"].labels(mode=mode).observe(upload_size_bytes)
    update_process_metrics()
    return time.perf_counter()


def finish_request(mode: str, client_id: str, status: str, started: float) -> None:
    duration = max(0.0, time.perf_counter() - started)
    METRICS["requests"].labels(mode=mode, status=status, client_id=metric_client_label(client_id)).inc()
    METRICS["request_hist"].labels(mode=mode, status=status).observe(duration)
    METRICS["request_summary"].labels(mode=mode, status=status).observe(duration)
    METRICS["active_requests"].labels(mode=mode).dec()
    update_process_metrics()


def render_single(client_id: str) -> None:
    upload = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"],
        key="single_image_upload",
        help="Images are limited to 20 MiB and 40 megapixels.",
    )
    if upload is not None:
        data = upload.getvalue()
        try:
            preview = decode_image(data)
            st.image(preview, caption=upload.name, use_container_width=True)
        except Exception as exc:
            st.warning(f"Preview unavailable: {exc}")
        if st.button("Generate caption", type="primary", key="single_caption_button"):
            image_format = normalize_image_format(upload.name)
            started = start_request("single", client_id, len(data))
            status = "error"
            try:
                image = decode_image(data)
                caption = generate_caption(image, "single", data)
                METRICS["images"].labels(mode="single", status="success", image_format=image_format).inc()
                METRICS["last_success"].set(time.time())
                status = "success"
                st.session_state.single_result = (hashlib.sha256(data).hexdigest(), upload.name, caption, len(data))
            except Exception as exc:
                record_image_error("single", exc, image_format)
                st.error(f"Captioning failed: {exc}")
            finally:
                finish_request("single", client_id, status, started)
    result = st.session_state.get("single_result")
    if result and upload is not None and result[0] == hashlib.sha256(upload.getvalue()).hexdigest():
        st.subheader("Caption")
        st.success(result[2])


def results_to_csv(results: list[dict[str, str]]) -> bytes:
    """Serialize batch results without adding a pandas dependency."""
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=("file", "status", "caption"))
    writer.writeheader()
    writer.writerows(results)
    return output.getvalue().encode("utf-8")


def render_bulk(client_id: str) -> None:
    upload = st.file_uploader(
        "Choose a ZIP archive of images",
        type=["zip"],
        key="bulk_zip_upload",
        help=f"Up to {MAX_IMAGES_PER_ZIP} images, {MAX_ZIP_UPLOAD_BYTES // (1024 * 1024)} MiB compressed, and {MAX_ZIP_UNCOMPRESSED_BYTES // (1024 * 1024)} MiB uncompressed.",
    )
    if upload is None:
        return
    zip_data = upload.getvalue()
    st.caption(f"Archive size: {len(zip_data) / (1024 * 1024):.2f} MiB")
    if not st.button("Process ZIP", type="primary", key="bulk_caption_button"):
        return

    mode = "bulk"
    request_started = start_request(mode, client_id, len(zip_data))
    batch_started = time.perf_counter()
    status = "error"
    successes = 0
    failures = 0
    batch_count = 0
    results: list[dict[str, str]] = []
    progress = None
    status_area = None
    METRICS["zip_bytes_summary"].observe(len(zip_data))
    try:
        if len(zip_data) > MAX_ZIP_UPLOAD_BYTES:
            reject_zip("too_large", f"ZIP archive exceeds {MAX_ZIP_UPLOAD_BYTES // (1024 * 1024)} MiB.")
        try:
            archive = zipfile.ZipFile(io.BytesIO(zip_data))
        except zipfile.BadZipFile as exc:
            reject_zip("bad_zip", "The upload is not a valid ZIP archive.")
            raise exc

        with archive:
            all_files = [info for info in archive.infolist() if not info.is_dir()]
            if len(all_files) > MAX_ARCHIVE_ENTRIES:
                reject_zip("too_many_files", f"The ZIP contains more than {MAX_ARCHIVE_ENTRIES} file entries.")
            if any(not validate_zip_path(info.filename) for info in all_files):
                reject_zip("path_traversal", "The ZIP contains an unsafe absolute or parent-traversal path.")

            total_uncompressed = sum(max(0, info.file_size) for info in all_files)
            if total_uncompressed > MAX_ZIP_UNCOMPRESSED_BYTES:
                reject_zip("too_large", "The ZIP's uncompressed content exceeds the 100 MiB limit.")
            expansion_ratio = total_uncompressed / max(len(zip_data), 1)
            METRICS["zip_ratio"].observe(expansion_ratio)
            if total_uncompressed > 5 * 1024 * 1024 and expansion_ratio > MAX_ZIP_EXPANSION_RATIO:
                reject_zip("zip_bomb", "The ZIP has an unsafe compression expansion ratio.")

            image_entries = []
            for info in all_files:
                path = PurePosixPath(info.filename.replace("\\", "/"))
                basename = path.name
                if basename.startswith("."):
                    METRICS["files_skipped"].labels(reason="hidden_file").inc()
                    continue
                if path.suffix.lower() not in IMAGE_EXTENSIONS:
                    METRICS["files_skipped"].labels(reason="non_image").inc()
                    continue
                if info.file_size > MAX_IMAGE_BYTES:
                    reject_zip("too_large", "At least one image entry exceeds the 20 MiB per-image limit.")
                image_entries.append(info)

            if not image_entries:
                reject_zip("no_images", "The ZIP archive contains no supported image files.")
            if len(image_entries) > MAX_IMAGES_PER_ZIP:
                reject_zip("too_many_files", f"The ZIP contains more than {MAX_IMAGES_PER_ZIP} supported images.")

            batch_count = len(image_entries)
            METRICS["batch_size"].observe(batch_count)
            METRICS["batch_size_summary"].observe(batch_count)
            METRICS["bulk_remaining"].set(batch_count)
            METRICS["bulk_progress"].set(0)
            progress = st.progress(0, text="Starting CPU inference...")
            status_area = st.empty()

            for index, info in enumerate(image_entries, start=1):
                item_started = time.perf_counter()
                position = position_bucket(index, batch_count)
                image_format = normalize_image_format(info.filename)
                try:
                    zip_read_started = time.perf_counter()
                    image_data = archive.read(info)
                    METRICS["zip_extraction"].observe(time.perf_counter() - zip_read_started)
                    image = decode_image(image_data)
                    caption = generate_caption(image, mode, image_data)
                    METRICS["images"].labels(mode=mode, status="success", image_format=image_format).inc()
                    METRICS["last_success"].set(time.time())
                    successes += 1
                    results.append({"file": info.filename, "status": "success", "caption": caption})
                except CaptioningModelLoadError as exc:
                    # A missing/broken model will fail every remaining item; stop instead of retrying 50 times.
                    failures += 1
                    record_image_error(mode, exc, image_format)
                    results.append({"file": info.filename, "status": "error", "caption": str(exc)[:200]})
                    raise
                except Exception as exc:
                    failures += 1
                    record_image_error(mode, exc, image_format)
                    results.append({"file": info.filename, "status": "error", "caption": str(exc)[:200]})
                finally:
                    METRICS["bulk_item_duration"].labels(position=position).observe(time.perf_counter() - item_started)
                METRICS["bulk_remaining"].set(batch_count - index)
                METRICS["bulk_progress"].set(index / batch_count)
                progress.progress(index / batch_count, text=f"Processed {index}/{batch_count} images")
                status_area.caption(f"Successful: {successes} · Failed: {failures}")

        status = "success" if failures == 0 else ("partial" if successes > 0 else "error")
        st.subheader("Batch results")
        st.dataframe(results, use_container_width=True, hide_index=True)
        st.download_button(
            "Download results as CSV",
            data=results_to_csv(results),
            file_name="caption_results.csv",
            mime="text/csv",
        )
        st.caption(f"Finished: {successes} successful, {failures} failed.")
    except Exception as exc:
        if isinstance(exc, zipfile.BadZipFile):
            METRICS["zip_rejected"].labels(reason="bad_zip").inc()
        # Model load failures were already attached to the in-flight image by record_image_error().
        if not isinstance(exc, CaptioningModelLoadError):
            METRICS["errors"].labels(mode=mode, error_type=error_label(exc)).inc()
        st.error(f"Bulk processing failed: {exc}")
    finally:
        duration = max(time.perf_counter() - batch_started, 1e-9)
        METRICS["bulk_batch_duration"].observe(duration)
        METRICS["last_batch_throughput"].set(successes / duration)
        METRICS["bulk_jobs"].labels(status=status).inc()
        finish_request(mode, client_id, status, request_started)
        METRICS["bulk_remaining"].set(0)
        METRICS["bulk_progress"].set(0)
        update_process_metrics()


def main() -> None:
    client_id = ensure_client_id()
    touch_session(client_id)
    update_process_metrics()
    st.title("CPU-only Image Captioning")
    st.markdown(
        "Generate captions locally with BLIP on the CPU. This app exposes application, inference, input-drift, "
        "and bulk-safety metrics for Prometheus and Grafana. The model downloads on first use and is cached in-process."
    )
    with st.sidebar:
        st.header("Run configuration")
        st.write("**Inference device:** CPU")
        st.write(f"**Model:** `{MODEL_ID}`")
        st.write(f"**Metrics endpoint:** `http://localhost:{METRICS_PORT}/metrics`")
        st.write(f"**Inference slots:** {MAX_CONCURRENT_INFERENCES}")
        st.caption(f"Random demo session token: `{client_id}`")
        mode = st.radio("Processing mode", ["Single image", "Bulk ZIP"], index=0)
        st.divider()
        st.caption("Session ID is a coursework tracking label, not a production identity. Never label metrics with filenames or captions.")

    if mode == "Single image":
        render_single(client_id)
    else:
        render_bulk(client_id)

    with st.expander("Metric interpretation"):
        st.markdown(
            "- **Counter:** cumulative events; use `rate()` or `increase()` for a windowed view.\n"
            "- **Gauge:** current state, such as RSS memory or active operations.\n"
            "- **Histogram:** latency/input distributions; use `histogram_quantile()` for p95/p99.\n"
            "- **Summary:** observations expose `_sum` and `_count`; calculate mean with `rate(_sum) / rate(_count)`.\n"
            "- **Confidence:** mean probability assigned to generated token IDs; this is a proxy, not calibrated semantic quality.\n"
            "- **Queue wait:** time waiting for the CPU inference semaphore; it separates application-level contention from model compute."
        )


if __name__ == "__main__":
    main()
