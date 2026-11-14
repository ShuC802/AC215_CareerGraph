"""Experimental skill-prediction API routes and structured Cloud Logging.

Isolated from resume extraction, retrieval, matching, and ranking.
"""

from __future__ import annotations

import functools
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

REPO = Path(__file__).resolve().parents[2]
for extra_path in (REPO / "shared", REPO / "src" / "skill-factor", REPO / "src" / "job-pipeline"):
    if str(extra_path) not in sys.path:
        sys.path.insert(0, str(extra_path))

from careergraph_jobs.storage import ObjectStore  # noqa: E402
from normalize import Normalizer  # noqa: E402
from skill_factor.models import SkillPredictorBundle  # noqa: E402

DEFAULT_BUNDLE_PATH = REPO / "data" / "models" / "skill_factor_bundle.json"

router = APIRouter(prefix="/experimental/skill-predictions", tags=["experimental-skill-predictions"])

MethodLiteral = Literal["point_estimate", "variational_em", "cooccurrence", "frequency"]


class SkillPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    observed_present: list[str] = Field(
        default_factory=list,
        description="Skills observed to be present in the posting (x_j = 1).",
    )
    observed_absent: list[str] = Field(
        default_factory=list,
        description="Skills explicitly observed to be absent in the posting (x_j = 0).",
    )
    unknown: list[str] | None = Field(
        default=None,
        description=(
            "Target unknown skills to score. When omitted, all vocabulary skills not in "
            "observed_present or observed_absent are treated as unknown and scored."
        ),
    )
    method: MethodLiteral | None = Field(
        default=None,
        description="Optional override of fitting method; defaults to the bundle's primary method.",
    )
    top_k: int = Field(default=5, ge=1, le=50)


def emit_cloud_log(severity: str, message: str, **fields: Any) -> None:
    """Write single-line structured JSON log ingested by Google Cloud Logging."""
    entry = {
        "severity": severity,
        "message": message,
        "component": "careergraph-skill-factor-api",
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        **fields,
    }
    print(json.dumps(entry, ensure_ascii=False, sort_keys=True), flush=True)


@functools.lru_cache(maxsize=2)
def _cached_bundle(uri: str) -> SkillPredictorBundle:
    if uri.startswith("gs://"):
        # Split gs://bucket/path/to/file.json into ObjectStore root + object key
        without_scheme = uri[5:]
        bucket_name, _, object_key = without_scheme.partition("/")
        if not bucket_name or not object_key:
            raise ValueError(f"Invalid SKILL_FACTOR_MODEL_URI: {uri!r}")
        store = ObjectStore(f"gs://{bucket_name}")
        return SkillPredictorBundle.from_dict(store.read_json(object_key))
    path = Path(uri)
    if not path.is_file():
        raise FileNotFoundError(f"Skill factor model bundle not found at {path}")
    return SkillPredictorBundle.from_dict(json.loads(path.read_text(encoding="utf-8")))


def load_skill_bundle() -> SkillPredictorBundle:
    uri = os.environ.get("SKILL_FACTOR_MODEL_URI", "").strip() or str(DEFAULT_BUNDLE_PATH)
    return _cached_bundle(uri)


@functools.lru_cache(maxsize=1)
def _normalizer() -> Normalizer:
    return Normalizer()


def _canonicalize_list(raw_names: list[str], field_name: str, vocab_set: set[str]) -> list[str]:
    norm = _normalizer()
    out: list[str] = []
    seen: set[str] = set()
    unrecognized: list[str] = []
    for raw in raw_names:
        if not isinstance(raw, str) or not raw.strip():
            raise HTTPException(
                status_code=422,
                detail={"error": "blank_skill_name", "field": field_name},
            )
        canon = norm.canonical(raw)
        if canon not in vocab_set:
            unrecognized.append(raw)
            continue
        if canon not in seen:
            seen.add(canon)
            out.append(canon)
    if unrecognized:
        raise HTTPException(
            status_code=422,
            detail={
                "error": "unrecognized_skills",
                "field": field_name,
                "unrecognized": unrecognized,
                "supported_vocabulary": sorted(vocab_set),
            },
        )
    return out


@router.get("/model")
def get_skill_model_metadata() -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        bundle = load_skill_bundle()
    except FileNotFoundError as exc:
        emit_cloud_log(
            "ERROR",
            "skill_model_unavailable",
            endpoint="/experimental/skill-predictions/model",
            http_status=503,
        )
        raise HTTPException(status_code=503, detail="Experimental skill factor model bundle is unavailable") from exc

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    emit_cloud_log(
        "INFO",
        "skill_model_metadata_served",
        endpoint="/experimental/skill-predictions/model",
        http_status=200,
        model_version=bundle.model_version,
        duration_ms=elapsed_ms,
    )
    return {
        "model_version": bundle.model_version,
        "experimental": True,
        "primary_method": bundle.primary_method,
        "available_methods": sorted(bundle.models.keys()),
        "vocabulary_size": len(bundle.vocabulary),
        "vocabulary": bundle.vocabulary,
        "provenance": bundle.provenance,
    }


@router.post("")
def predict_skills(req: SkillPredictionRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        bundle = load_skill_bundle()
    except FileNotFoundError as exc:
        emit_cloud_log(
            "ERROR",
            "skill_model_unavailable",
            endpoint="/experimental/skill-predictions",
            http_status=503,
        )
        raise HTTPException(status_code=503, detail="Experimental skill factor model bundle is unavailable") from exc

    vocab_set = set(bundle.vocabulary)
    try:
        present = _canonicalize_list(req.observed_present, "observed_present", vocab_set)
        absent = _canonicalize_list(req.observed_absent, "observed_absent", vocab_set)
        unknown = (
            _canonicalize_list(req.unknown, "unknown", vocab_set)
            if req.unknown is not None
            else None
        )

        present_set = set(present)
        absent_set = set(absent)
        unknown_set = set(unknown) if unknown is not None else set()

        conflicts = sorted(
            (present_set & absent_set)
            | (present_set & unknown_set)
            | (absent_set & unknown_set)
        )
        if conflicts:
            raise HTTPException(
                status_code=422,
                detail={
                    "error": "conflicting_skill_states",
                    "conflicting_skills": conflicts,
                    "message": "Each skill may belong to at most one of observed_present, observed_absent, or unknown.",
                },
            )
    except HTTPException as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        emit_cloud_log(
            "WARNING",
            "skill_prediction_rejected",
            endpoint="/experimental/skill-predictions",
            http_status=exc.status_code,
            model_version=bundle.model_version,
            duration_ms=elapsed_ms,
        )
        raise

    try:
        result = bundle.predict(
            observed_present=present,
            observed_absent=absent,
            unknown=unknown,
            method=req.method,
            top_k=req.top_k,
        )
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        emit_cloud_log(
            "ERROR",
            "skill_prediction_failed",
            endpoint="/experimental/skill-predictions",
            http_status=500,
            model_version=bundle.model_version,
            duration_ms=elapsed_ms,
            error_type=type(exc).__name__,
        )
        raise HTTPException(status_code=500, detail="Skill prediction failed") from exc

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    result["inference_ms"] = elapsed_ms
    emit_cloud_log(
        "INFO",
        "skill_prediction_completed",
        endpoint="/experimental/skill-predictions",
        http_status=200,
        model_version=bundle.model_version,
        method=result["method"],
        observed_present_count=len(present),
        observed_absent_count=len(absent),
        unknown_evaluated_count=result["unknown_evaluated_count"],
        duration_ms=elapsed_ms,
    )
    return result
