"""API tests. A small TF-IDF + LR model is trained on committed labels in a temporary folder, so the tests need no
model files and no network. Set SERVED_MODEL_DIR to also check the real served model."""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src" / "line-classifier"))
sys.path.insert(0, str(ROOT / "src" / "line-classifier-api"))

JD = """Who we are
About Acme
We build payment software for small businesses.
What you'll do
- Build dashboards and data pipelines for the finance team
Minimum requirements
- 3+ years of experience with SQL and Python
- Bachelor's degree in Statistics, Computer Science or a related field
- Strong communication skills
Benefits
- Health insurance and 401(k)
"""


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory) -> Path:
    from train import fit, load_rows
    rows = [r for r in load_rows("llm", "line-guide-v2") if r["split"] == "train" and r["y"] is not None][:3000]
    feats, clf = fit(rows, ["text", "heading", "simple"], 4.0, 20000, 3)
    folder = tmp_path_factory.mktemp("model")
    joblib.dump({"features": feats, "clf": clf, "threshold": 0.5, "config": {}}, folder / "model.joblib")
    (folder / "metrics.json").write_text(json.dumps({"name": "tiny-tfidf-test"}), encoding="utf-8")
    return folder


def make_client(model_dir: Path, **env) -> TestClient:
    os.environ.update({"MODEL_DIR": str(model_dir), "MAX_CHARS": "5000", **env})
    import app as app_module
    app_module = importlib.reload(app_module)
    return TestClient(app_module.app)


@pytest.fixture(scope="module")
def client(tiny_model_dir):
    with make_client(tiny_model_dir) as c:   # 'with' runs start-up, which loads the model
        yield c


def test_health_reports_loaded_model(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model"] == "tiny-tfidf-test"
    assert body["threshold"] == 0.5


def test_classify_returns_one_row_per_nonempty_line(client):
    r = client.post("/classify-lines", json={"description_text": JD, "job_id": "test-1"})
    assert r.status_code == 200
    body = r.json()
    assert body["n_lines"] == len([l for l in JD.splitlines() if l.strip()]) == len(body["lines"])
    assert body["n_kept"] == len(body["kept_text"]) == sum(l["keep"] for l in body["lines"])
    assert all(0.0 <= l["score"] <= 1.0 for l in body["lines"])
    by_text = {l["text"]: l for l in body["lines"]}
    assert by_text["Minimum requirements"]["is_heading"] == 1                       # heading detected
    sql = by_text["3+ years of experience with SQL and Python"]
    assert sql["section_heading"] == "Minimum requirements" and sql["keep"] is True  # bullet stripped, kept
    assert by_text["Health insurance and 401(k)"]["keep"] is False


def test_rejects_empty_and_oversized_input(client):
    assert client.post("/classify-lines", json={"description_text": ""}).status_code == 422
    assert client.post("/classify-lines", json={"description_text": "   \n  "}).status_code == 422
    assert client.post("/classify-lines", json={}).status_code == 422
    assert client.post("/classify-lines", json={"description_text": "x" * 5001}).status_code == 413


def test_each_request_is_logged_as_json(client):
    import io
    import logging
    import app as app_module
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(app_module.JSONFormatter())   # the formatter the service writes to stdout with
    app_module.log.addHandler(handler)
    try:
        client.post("/classify-lines", json={"description_text": JD, "job_id": "log-check"})
    finally:
        app_module.log.removeHandler(handler)
    entries = [json.loads(l) for l in stream.getvalue().splitlines()]
    entry = next(e for e in entries if e.get("event") == "classify")
    assert entry["severity"] == "INFO" and entry["job_id"] == "log-check"
    assert {"request_id", "latency_ms", "n_lines", "n_kept", "model"} <= entry.keys()


def test_missing_model_reports_not_loaded(tmp_path):
    with make_client(tmp_path / "missing") as c:
        assert c.get("/health").json()["status"] == "model_not_loaded"


@pytest.mark.skipif(not os.environ.get("SERVED_MODEL_DIR"), reason="set SERVED_MODEL_DIR to test the real model")
def test_served_model_keeps_requirements_and_drops_benefits():
    with make_client(Path(os.environ["SERVED_MODEL_DIR"])) as c:
        lines = {l["text"]: l for l in c.post("/classify-lines", json={"description_text": JD}).json()["lines"]}
    assert lines["3+ years of experience with SQL and Python"]["keep"] is True
    assert lines["Health insurance and 401(k)"]["keep"] is False
    assert lines["Strong communication skills"]["keep"] is False
