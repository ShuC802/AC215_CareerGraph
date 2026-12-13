"""Offline checks of the experimental skill-prediction route. The model is fitted from the fixed job snapshot."""

import sys
from pathlib import Path

from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src" / "api-service"))
import app as api  # noqa: E402

client = TestClient(api.app)
URL = "/experimental/skill-predictions"


def test_ranks_the_other_skills():
    body = client.post(URL, json={"skills": ["python3", "PyTorch", "juggling"], "top_k": 3}).json()
    assert body["skills"] == ["python", "pytorch"]  # "python3" is an alias of python in data/aliases.json
    assert body["ignored"] == ["juggling"]
    names = [item["skill"] for item in body["predictions"]]
    probabilities = [item["probability"] for item in body["predictions"]]
    assert len(names) == 3
    assert not {"python", "pytorch"} & set(names)  # a skill in the request is never predicted
    assert probabilities == sorted(probabilities, reverse=True)
    assert names[0] == "sql"  # holds for the fixed 239-job snapshot with aliases v0.6


def test_rejects_a_request_without_a_known_skill():
    assert client.post(URL, json={"skills": ["juggling"]}).status_code == 422
    assert client.post(URL, json={"skills": []}).status_code == 422
    assert client.post(URL, json={"skills": ["python"], "top_k": 0}).status_code == 422


def test_related_skills_for_one_job_card(monkeypatch):
    related = api.related({"requirements": [{"source_quote": "Experience with Python and PyTorch"}]})
    assert related["listed"] == ["python", "pytorch"]
    assert [item["skill"] for item in related["often_also"]] == ["sql", "tensorflow", "deep learning"]
    assert api.related({"requirements": [{"source_quote": "Strong communication"}]}) is None  # no known skill
    # A failure in the experimental line must not break the matches page.
    monkeypatch.setattr(api, "related_skills", lambda jd, catalog: 1 / 0)
    assert api.related({"requirements": []}) is None


def test_lists_the_skills_the_model_knows():
    body = client.get(URL).json()
    assert "python" in body["skills"]
    assert set(body["fitted_on_sha256"]) == {"data/jobs/job.json", "data/processed/jd_requirements.jsonl",
                                             "data/aliases.json"}
