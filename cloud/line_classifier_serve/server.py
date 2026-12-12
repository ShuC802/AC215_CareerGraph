"""HTTP service for the v5 JD line classifier (labels G / S / I, 3 seeds averaged).

GET  /health    -> {"status": "ok"}
GET  /metadata  -> {"model": "careergraph-line-classifier-v5-sha256-<64 hex>"}
POST /predict   {"description_text": "..."} ->
     {"model": ..., "lines": [{"n", "text", "section_heading", "sub_heading", "is_heading",
       "had_bullet", "ends_with_colon", "has_digit", "n_words", "src", "G", "S", "I"}, ...]}

Lines come from ``cg_v5.prepare`` and scores from ``select_v5.score_lines``: the same files the
job pipeline imports, so the pipeline can check that the lines it parses are the lines scored.
The model version is a fingerprint of the three checkpoints and the line-splitting version,
so the pipeline's score and parse caches change whenever either does.

Checkpoints: MODEL_URI (a GCS folder, gs://.../serving/<tag>/) is downloaded at start-up. Each Cloud Run
revision carries its own MODEL_URI, so a revision always serves the same model and rolling back
traffic to an older revision also rolls back the model. Without MODEL_URI, MODEL_DIR is read (tests,
local runs with mounted checkpoints).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "jd-parser"))

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/app/model"))
MODEL_URI = os.environ.get("MODEL_URI", "")
DOWNLOAD_DIR = Path(os.environ.get("MODEL_DOWNLOAD_DIR", "/tmp/model"))
CHECKPOINTS = ("model3label_v5_s1.pt", "model3label_v5_s2.pt", "model3label_v5_s3.pt")
INFERENCE_VERSION = "lines-cg_v5-score-v5"   # bump when splitting, features or scoring change
MAX_REQUEST_BYTES = 1_000_000
MAX_TEXT_CHARS = 100_000
LOGGER = logging.getLogger("line_classifier_serve")


class V5Scorer:
    def __init__(self, model_dir: Path, device: str = "cpu"):
        import select_v5

        paths = [model_dir / name for name in CHECKPOINTS]
        missing = [p.name for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing checkpoints under {model_dir}: {missing}")
        self.select = select_v5
        self.models = select_v5.load_models([str(p) for p in paths], device=device)

    def classify(self, description: str) -> list[dict]:
        import cg_v5

        lines = cg_v5.prepare(description)
        if not lines:
            return []
        scores = self.select.score_lines(self.models, lines)
        return [{**{k: r[k] for k in ("n", "text", "section_heading", "sub_heading", "is_heading", "had_bullet",
                                       "ends_with_colon", "has_digit", "n_words", "src")},
                 **{k: float(x) for k, x in zip(self.select.KINDS, p)}} for r, p in zip(lines, scores)]


def model_version(model_dir: Path, inference_version: str = INFERENCE_VERSION) -> str:
    digest = hashlib.sha256(b"inference\0" + inference_version.encode() + b"\0")
    for name in CHECKPOINTS:
        content = hashlib.sha256()
        with (model_dir / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                content.update(chunk)
        digest.update(name.encode() + b"\0" + content.digest())
    return "careergraph-line-classifier-v5-sha256-" + digest.hexdigest()


def fetch_checkpoints(uri: str, dest: Path) -> Path:
    """Download the three checkpoints under gs://bucket/folder into dest (a local folder is used as is)."""
    if not uri.startswith("gs://"):
        return Path(uri)
    from google.cloud import storage

    bucket_name, _, prefix = uri[len("gs://"):].partition("/")
    bucket = storage.Client().bucket(bucket_name)
    dest.mkdir(parents=True, exist_ok=True)
    for name in CHECKPOINTS:
        bucket.blob(f"{prefix.rstrip('/')}/{name}").download_to_filename(dest / name)
    return dest


def make_handler(model, version: str):
    class Handler(BaseHTTPRequestHandler):
        def respond(self, status: int, body: dict) -> None:
            payload = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            if self.path == "/health":
                self.respond(200, {"status": "ok"})
            elif self.path == "/metadata":
                self.respond(200, {"model": version})
            else:
                self.respond(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if self.path != "/predict":
                self.respond(404, {"error": "not_found"})
                return
            if self.headers.get_content_type() != "application/json":
                self.respond(415, {"error": "content_type_must_be_application_json"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if not 0 < length <= MAX_REQUEST_BYTES:
                self.respond(413 if length > MAX_REQUEST_BYTES else 400, {"error": "invalid_content_length"})
                return
            try:
                request = json.loads(self.rfile.read(length))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self.respond(400, {"error": "invalid_json"})
                return
            if not isinstance(request, dict) or not isinstance(request.get("description_text"), str):
                self.respond(400, {"error": "description_text_must_be_a_string"})
                return
            description = request["description_text"]
            if not description.strip() or len(description) > MAX_TEXT_CHARS:
                self.respond(400, {"error": "description_text_must_be_1_to_100000_characters"})
                return
            start = time.monotonic()
            try:
                lines = model.classify(description)
            except Exception:
                LOGGER.exception("prediction_failed")
                self.respond(500, {"error": "prediction_failed"})
                return
            LOGGER.info("prediction_complete lines=%d duration_ms=%d", len(lines),
                        round((time.monotonic() - start) * 1000))
            self.respond(200, {"model": version, "lines": lines})

        def log_message(self, format: str, *args) -> None:
            LOGGER.info("http %s", format % args)

    return Handler


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    model_dir = fetch_checkpoints(MODEL_URI, DOWNLOAD_DIR) if MODEL_URI else MODEL_DIR
    model = V5Scorer(model_dir)
    version = model_version(model_dir)
    if model_dir == DOWNLOAD_DIR:          # Cloud Run's /tmp is memory: free it once the weights are loaded
        for name in CHECKPOINTS:
            (DOWNLOAD_DIR / name).unlink(missing_ok=True)
    LOGGER.info("model_source %s", MODEL_URI or MODEL_DIR)
    port = int(os.environ.get("PORT", "8080"))
    server = ThreadingHTTPServer(("0.0.0.0", port), make_handler(model, version))
    LOGGER.info("model_loaded port=%d model=%s", port, version)
    server.serve_forever()


if __name__ == "__main__":
    main()
