"""Offline checks of the experimental skill-prediction route. The model is fitted from the fixed job snapshot."""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src" / "api-service"))
import app as api  # noqa: E402
import skill_predictions  # noqa: E402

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
    assert names == ["sql", "tensorflow", "deep learning"]  # holds for the fixed 239-job snapshot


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
    # The model is served because it passed its validation gate on these postings.
    assert body["served"] is True and body["validation"]["passed"] is True
    assert [check["check"] for check in body["validation"]["checks"]] == [
        "postings", "employers", "recall_at_3_gain", "masked_log_loss_change"]
    assert set(body["fitted_on_sha256"]) == {"data/jobs/job.json", "data/processed/jd_requirements.jsonl",
                                             "data/aliases.json"}


@pytest.fixture
def fresh_model():
    """The check and the fit are remembered per job catalog; a test that changes the gate starts clean."""
    for cached in (skill_predictions.validation, skill_predictions.predictor):
        cached.cache_clear()
    yield
    for cached in (skill_predictions.validation, skill_predictions.predictor):
        cached.cache_clear()


def test_matches_result_carries_the_model_scores():
    scores = api.skill_model()
    assert scores["postings"] == 232
    assert scores["recall_at_3"] > scores["baseline_recall_at_3"]   # what the gate requires
    assert api.view({"resume_id": "r", "jobs": []})["skill_model"] is None   # no cards: nothing to explain


def test_served_model_is_tuned_for_the_case_it_serves():
    bundle, _ = skill_predictions.predictor(None, None)
    model = bundle.models["cooccurrence"]
    # Only listed skills are ever given, so no weight for absent skills is searched (see candidate_grids).
    assert model.neg_weight == 0.0 and 0.0 < model.pos_weight <= 1.0


def test_two_requests_for_a_new_catalog_fit_the_model_once(monkeypatch, fresh_model):
    import threading
    import time
    calls = []
    real = skill_predictions.gate

    def slow_gate(*args, **kwargs):
        calls.append(1)
        time.sleep(0.2)   # long enough for the second request to arrive
        return real(*args, **kwargs)
    monkeypatch.setattr(skill_predictions, "gate", slow_gate)
    threads = [threading.Thread(target=api.skill_model) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(calls) == 1


@pytest.mark.parametrize("failing_gate", [
    lambda *args, **kwargs: {"passed": False, "checks": [{"check": "recall_at_3_gain", "passed": False}]},
    lambda *args, **kwargs: 1 / 0,   # a crash in the evaluation counts as a fail
])
def test_a_model_that_fails_its_gate_is_not_served(monkeypatch, fresh_model, failing_gate):
    monkeypatch.setattr(skill_predictions, "gate", failing_gate)
    assert api.related({"requirements": [{"source_quote": "Experience with Python and PyTorch"}]}) is None
    assert api.skill_model() is None
    body = client.get(URL).json()
    assert body["served"] is False and body["skills"] == [] and body["validation"]["passed"] is False
    assert client.post(URL, json={"skills": ["python"]}).status_code == 503


def test_model_is_not_served_when_the_checked_files_are_not_the_fitted_files(monkeypatch, fresh_model):
    monkeypatch.setattr(skill_predictions, "gate", lambda *args, **kwargs: {"passed": True, "source_sha256": {}})
    assert skill_predictions.predictor(None, None) is None
