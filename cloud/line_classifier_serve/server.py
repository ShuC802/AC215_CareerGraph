"""HTTP wrapper for the exported five-epoch JD line classifier."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/app/model"))
MAX_REQUEST_BYTES = 1_000_000
MAX_TEXT_CHARS = 100_000
LOGGER = logging.getLogger("line_classifier_serve")


def load_model(model_dir: Path):
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "src" / "line-classifier"))
    from classify import LineClassifier

    if not (model_dir / "head.pt").is_file() or not (model_dir / "encoder" / "config.json").is_file():
        raise FileNotFoundError(f"Expected exported head.pt and encoder/config.json under {model_dir}")
    return LineClassifier(model_dir, device="cpu")


def model_version(model_dir: Path, code_paths: list[Path] | None = None) -> str:
    """Fingerprint the exported artifacts and the code that produces scores."""
    root = Path(__file__).resolve().parents[2]
    if code_paths is None:
        code_paths = [Path(__file__), root / "src/line-classifier/classify.py",
                      root / "src/line-classifier/train_transformer.py",
                      root / "src/jd-parser/clause_router.py"]
    files = [("model/" + p.relative_to(model_dir).as_posix(), p)
             for p in model_dir.rglob("*") if p.is_file()]
    if not files:
        raise FileNotFoundError("Cannot version an empty model directory")
    files.extend(("code/" + str(i) + "/" + p.name, p) for i, p in enumerate(code_paths))
    digest = hashlib.sha256()
    for name, path in sorted(files):
        content = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                content.update(chunk)
        digest.update(name.encode() + b"\0" + content.digest())
    return "careergraph-line-classifier-v2-sha256-" + digest.hexdigest()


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
                self.respond(413 if length > MAX_REQUEST_BYTES else 400,
                             {"error": "invalid_content_length"})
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
            elapsed_ms = round((time.monotonic() - start) * 1000)
            LOGGER.info("prediction_complete lines=%d duration_ms=%d", len(lines), elapsed_ms)
            self.respond(200, {"model": version, "lines": lines})

        def log_message(self, format: str, *args) -> None:
            LOGGER.info("http %s", format % args)

    return Handler


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    model = load_model(MODEL_DIR)
    version = model_version(MODEL_DIR)
    port = int(os.environ.get("PORT", "8080"))
    server = ThreadingHTTPServer(("0.0.0.0", port), make_handler(model, version))
    LOGGER.info("model_loaded port=%d model=%s", port, version)
    server.serve_forever()


if __name__ == "__main__":
    main()
