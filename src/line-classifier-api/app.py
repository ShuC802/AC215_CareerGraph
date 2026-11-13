"""CareerGraph line-classifier API: which lines of a job description should be checked against a resume.

Endpoints
    GET  /health           model name, threshold, whether it is loaded
    POST /classify-lines   {"description_text": "...", "job_id": "optional"} -> one score and keep decision per line

The model folder comes from MODEL_DIR (default <root>/models/served): model 3 (encoder/ + head.pt) or model 1
(model.joblib), as produced in src/line-classifier. Every request is logged as one JSON line on stdout, which
Cloud Run sends to Cloud Logging as a structured entry (severity, request_id, latency_ms, n_lines, n_kept, model).
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src" / "line-classifier"))

MODEL_DIR = Path(os.environ.get("MODEL_DIR", str(ROOT / "models" / "served")))
MAX_CHARS = int(os.environ.get("MAX_CHARS", "50000"))
API_VERSION = "line-classifier-api-v1"


class JSONFormatter(logging.Formatter):
    """One JSON object per line; Cloud Logging reads 'severity' and 'message' and keeps the other fields."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {"severity": record.levelname, "message": record.getMessage(), "logger": record.name}
        entry.update(getattr(record, "fields", {}))
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False)


log = logging.getLogger("line-classifier-api")
if not log.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONFormatter())
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False

_lock = threading.Lock()
_state: dict = {"clf": None, "model": None}


def model_name(model_dir: Path) -> str:
    metrics = model_dir / "metrics.json"
    if metrics.exists():
        return json.loads(metrics.read_text(encoding="utf-8")).get("name", model_dir.name)
    return model_dir.name


def classifier():
    """Load the model once (thread-safe); later calls reuse it."""
    if _state["clf"] is None:
        with _lock:
            if _state["clf"] is None:
                from classify import LineClassifier
                started = time.time()
                _state["clf"] = LineClassifier(MODEL_DIR)
                _state["model"] = model_name(MODEL_DIR)
                log.info("model loaded", extra={"fields": {
                    "event": "model_loaded", "model": _state["model"], "model_dir": str(MODEL_DIR),
                    "threshold": _state["clf"].threshold, "load_seconds": round(time.time() - started, 2)}})
    return _state["clf"]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.environ.get("WARMUP", "1") == "1":   # load at start-up so the first request is not slow
        try:
            classifier()
        except Exception:
            log.exception("model failed to load", extra={"fields": {"event": "model_load_error",
                                                                     "model_dir": str(MODEL_DIR)}})
    yield


app = FastAPI(title="CareerGraph line classifier", version=API_VERSION, lifespan=lifespan)


class ClassifyRequest(BaseModel):
    description_text: str = Field(min_length=1, description="Full job description text; lines are split on newlines")
    job_id: str | None = Field(default=None, description="Optional caller ID, echoed in logs")


class Line(BaseModel):
    line_no: int
    text: str
    section_heading: str
    is_heading: int
    score: float
    keep: bool


class ClassifyResponse(BaseModel):
    request_id: str
    model: str
    threshold: float
    n_lines: int
    n_kept: int
    latency_ms: float
    kept_text: list[str]
    lines: list[Line]


@app.get("/health")
def health() -> dict:
    loaded = _state["clf"] is not None
    return {"status": "ok" if loaded else "model_not_loaded", "api_version": API_VERSION,
            "model": _state["model"], "threshold": _state["clf"].threshold if loaded else None}


@app.post("/classify-lines", response_model=ClassifyResponse)
def classify_lines(req: ClassifyRequest) -> ClassifyResponse:
    request_id = uuid.uuid4().hex[:12]
    if not req.description_text.strip():
        raise HTTPException(status_code=422, detail="description_text is empty")
    if len(req.description_text) > MAX_CHARS:
        log.warning("request too large", extra={"fields": {"event": "rejected", "request_id": request_id,
                                                           "chars": len(req.description_text)}})
        raise HTTPException(status_code=413, detail=f"description_text longer than {MAX_CHARS} characters")
    started = time.time()
    clf = classifier()
    lines = clf.classify(req.description_text)
    latency_ms = round((time.time() - started) * 1000, 1)
    kept = [line["text"] for line in lines if line["keep"]]
    log.info("classified", extra={"fields": {
        "event": "classify", "request_id": request_id, "job_id": req.job_id, "model": _state["model"],
        "chars": len(req.description_text), "n_lines": len(lines), "n_kept": len(kept), "latency_ms": latency_ms}})
    return ClassifyResponse(request_id=request_id, model=_state["model"], threshold=clf.threshold, n_lines=len(lines),
                            n_kept=len(kept), latency_ms=latency_ms, kept_text=kept, lines=lines)


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.error("unhandled error", exc_info=exc, extra={"fields": {"event": "error", "path": request.url.path}})
    return JSONResponse(status_code=500, content={"detail": "internal error"})
