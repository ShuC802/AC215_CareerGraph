"""Offline unit and integration tests for /experimental/skill-predictions and Cloud Logging."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.special import expit

REPO = Path(__file__).resolve().parents[3]
for p in (REPO / "src" / "api-service", REPO / "src" / "skill-factor"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import app as api  # noqa: E402
import skill_predictions as sp  # noqa: E402
from skill_factor.models import (  # noqa: E402
    CooccurrenceBaseline,
    FrequencyBaseline,
    PointEstimateFactorModel,
    SkillPredictorBundle,
    VariationalEMFactorModel,
)


@pytest.fixture
def bundle_file(tmp_path: Path) -> Path:
    rng = np.random.default_rng(123)
    z = rng.normal(size=(160, 2))
    # Factor 0: python, pytorch, deep learning; Factor 1: spark, airflow, dbt
    W = np.array(
        [
            [1.6, 0.2],
            [1.8, -0.3],
            [1.7, -0.2],
            [0.1, 1.8],
            [0.0, 1.7],
            [0.0, 1.6],
        ],
        dtype=np.float64,
    )
    b = np.array([0.4, -0.4, -0.4, -0.3, -0.4, -0.4], dtype=np.float64)
    X = (rng.uniform(size=(160, 6)) < expit(z @ W.T + b[None, :])).astype(np.int8)
    vocab = ["python", "pytorch", "deep learning", "spark", "airflow", "dbt"]

    bundle = SkillPredictorBundle(
        model_version="skill-factor-test-v1",
        primary_method="point_estimate",
        vocabulary=vocab,
        models={
            "frequency": FrequencyBaseline(alpha=1.0).fit(X),
            "cooccurrence": CooccurrenceBaseline(tau=3.0, neg_weight=0.5).fit(X),
            "point_estimate": PointEstimateFactorModel(n_factors=2, reg_loading=5.0, seed=123).fit(X),
            "variational_em": VariationalEMFactorModel(n_factors=2, reg_loading=1.0, seed=123).fit(X),
        },
        provenance={"cloud_ml_job_id": "job-999", "wandb_run_id": "wb-123"},
    )
    out = tmp_path / "skill_factor_bundle.json"
    out.write_text(json.dumps(bundle.to_dict()), encoding="utf-8")
    return out


@pytest.fixture
def exp_client(monkeypatch, tmp_path, bundle_file):
    sp._cached_bundle.cache_clear()
    monkeypatch.setenv("SKILL_FACTOR_MODEL_URI", str(bundle_file))
    monkeypatch.delenv("RETRIEVAL_DATABASE_URL", raising=False)
    monkeypatch.setattr(api, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(api, "POOL", Mock())
    with TestClient(api.app) as client:
        yield client
    sp._cached_bundle.cache_clear()


def test_model_metadata_endpoint_returns_version_and_provenance(exp_client):
    resp = exp_client.get("/experimental/skill-predictions/model")
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_version"] == "skill-factor-test-v1"
    assert body["experimental"] is True
    assert body["primary_method"] == "point_estimate"
    assert set(body["available_methods"]) == {"frequency", "cooccurrence", "point_estimate", "variational_em"}
    assert "pytorch" in body["vocabulary"]
    assert body["provenance"]["cloud_ml_job_id"] == "job-999"


@pytest.mark.parametrize("method", ["point_estimate", "variational_em", "cooccurrence"])
def test_api_preserves_observed_present_observed_absent_and_unknown(exp_client, capsys, method):
    # 1. spark is observed-present (via alias 'Apache Spark'), airflow is unknown -> predict dbt
    r_unk = exp_client.post(
        "/experimental/skill-predictions",
        json={
            "observed_present": ["Apache Spark"],
            "observed_absent": [],
            "unknown": ["dbt"],
            "method": method,
        },
    )
    assert r_unk.status_code == 200
    b_unk = r_unk.json()
    assert b_unk["model_version"] == "skill-factor-test-v1"
    assert b_unk["method"] == method
    assert b_unk["observed_present"] == ["spark"]
    assert b_unk["observed_absent"] == []
    p_unk = b_unk["predictions"][0]["probability"]

    # 2. spark is observed-present, airflow is observed-absent -> dbt probability drops
    r_abs = exp_client.post(
        "/experimental/skill-predictions",
        json={
            "observed_present": ["spark"],
            "observed_absent": ["Apache Airflow"],
            "unknown": ["dbt"],
            "method": method,
        },
    )
    assert r_abs.status_code == 200
    p_abs = r_abs.json()["predictions"][0]["probability"]

    # 3. spark and airflow both observed-present -> dbt probability rises
    r_pres = exp_client.post(
        "/experimental/skill-predictions",
        json={
            "observed_present": ["spark", "airflow"],
            "observed_absent": [],
            "unknown": ["dbt"],
            "method": method,
        },
    )
    assert r_pres.status_code == 200
    p_pres = r_pres.json()["predictions"][0]["probability"]

    assert p_abs < p_unk < p_pres, (method, p_abs, p_unk, p_pres)

    # Verify structured Cloud Logging JSON lines on stdout
    captured = [
        json.loads(line)
        for line in capsys.readouterr().out.splitlines()
        if line.strip().startswith("{")
    ]
    assert len(captured) >= 3
    last_log = captured[-1]
    assert last_log["severity"] == "INFO"
    assert last_log["message"] == "skill_prediction_completed"
    assert last_log["model_version"] == "skill-factor-test-v1"
    assert last_log["observed_present_count"] == 2
    assert last_log["observed_absent_count"] == 0
    assert last_log["http_status"] == 200


def test_api_rejects_conflicting_and_unrecognized_skills_with_422(exp_client):
    # Conflict between observed_present and observed_absent (including via alias!)
    conflict = exp_client.post(
        "/experimental/skill-predictions",
        json={
            "observed_present": ["Apache Spark"],
            "observed_absent": ["spark"],
        },
    )
    assert conflict.status_code == 422
    assert conflict.json()["detail"]["error"] == "conflicting_skill_states"

    # Conflict between observed_present and unknown
    conflict2 = exp_client.post(
        "/experimental/skill-predictions",
        json={
            "observed_present": ["pytorch"],
            "unknown": ["pytorch"],
        },
    )
    assert conflict2.status_code == 422

    # Unrecognized skill outside model vocabulary
    bad_vocab = exp_client.post(
        "/experimental/skill-predictions",
        json={"observed_present": ["quantum-alchemy-9000"]},
    )
    assert bad_vocab.status_code == 422
    assert bad_vocab.json()["detail"]["error"] == "unrecognized_skills"


def test_existing_resume_ranking_endpoints_remain_unchanged(exp_client):
    assert exp_client.get("/health").json()["ok"] is True
    resp = exp_client.post(
        "/runs",
        data={"sample_resume": "true", "role_families": ["DS"], "levels": ["new_grad"]},
    )
    assert resp.status_code == 202
    api.POOL.submit.assert_called_once()
