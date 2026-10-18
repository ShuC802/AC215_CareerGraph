"""Offline API contract checks. No resume parsing or cloud calls run here."""

import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src" / "api-service"))
import app as api  # noqa: E402


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(api, "POOL", Mock())
    with TestClient(api.app) as test_client:
        yield test_client


def test_health(client):
    assert client.get("/health").json()["ok"] is True


def test_upload_requires_valid_resume_and_preferences(client):
    assert client.post("/runs", data={"sample_resume": "true"}).status_code == 422
    assert client.post("/runs", data={"sample_resume": "true", "role_families": "DS",
                                      "levels": "invalid"}).status_code == 422
    assert client.post("/runs", data={"role_families": "DS", "levels": "new_grad"},
                       files={"resume_file": ("resume.pdf", b"not a pdf", "application/pdf")}).status_code == 422


def test_sample_request_saves_independent_preferences_and_queues_work(client):
    response = client.post("/runs", data={"sample_resume": "true",
                                           "role_families": ["DS", "MLE"],
                                           "levels": ["intern", "new_grad"]})
    assert response.status_code == 202
    run_id = response.json()["run_id"]
    assert len(run_id) == 32
    folder = api.RUNS / run_id
    assert json.loads((folder / "preferences.json").read_text()) == {
        "role_families": ["DS", "MLE"], "levels": ["intern", "new_grad"]}
    assert (folder / "resume.txt").exists()
    assert client.get(f"/runs/{run_id}").json()["status"] == "queued"
    api.POOL.submit.assert_called_once()


def test_result_changes_from_preliminary_to_complete(client, monkeypatch):
    run_id = "a" * 32
    folder = api.RUNS / run_id
    folder.mkdir(parents=True)
    api.state(folder, "running", "matching")
    api.write_json(folder / "preliminary.json", {"phase": "preliminary", "jobs": []})
    assert client.get(f"/runs/{run_id}/result").json()["phase"] == "preliminary"

    api.write_json(folder / "report.json", {"jobs": []})
    monkeypatch.setattr(api, "view", lambda report: {"phase": "complete", "jobs": report["jobs"]})
    api.state(folder, "complete", "complete")
    assert client.get(f"/runs/{run_id}/result").json() == {"phase": "complete", "jobs": []}
    assert client.get("/runs/not-a-run-id").status_code == 404


def test_process_runs_stages_in_order_and_saves_result(client, monkeypatch, tmp_path):
    run_id = "b" * 32
    folder = api.RUNS / run_id
    folder.mkdir(parents=True)
    (folder / "resume.txt").write_text("Synthetic resume", encoding="utf-8")
    preferences = {"role_families": ["DS"], "levels": ["new_grad"]}
    api.write_json(folder / "preferences.json", preferences)
    jd_path = tmp_path / "jds.jsonl"
    jd_path.write_text(json.dumps({"job_id": "job-1", "snapshot_id": "s1",
                                   "requirements": []}) + "\n", encoding="utf-8")
    monkeypatch.setattr(api, "JDS", jd_path)
    monkeypatch.setattr(api, "shortlist", lambda profile, selected: {
        "job_ids": ["job-1"], "pool_count": 1, "groups": [], "embedding": {}})
    monkeypatch.setattr(api, "preliminary", lambda retrieval: {
        "phase": "preliminary", "candidate_count": 1, "jobs": []})
    monkeypatch.setattr(api, "view", lambda report: {
        "phase": "complete", "jobs": report["jobs"]})
    stages = []

    def fake_command(run_folder, stage, args):
        stages.append(stage)
        if stage == "resume_parsing":
            api.write_json(run_folder / "profile" / "resume_profile.json",
                           {"resume_id": run_id, "evidence": [{"source_text": "Python"}]})
        elif stage == "recommendation":
            api.write_json(run_folder / "report.json", {"jobs": [{"job_id": "job-1"}]})

    monkeypatch.setattr(api, "command", fake_command)
    api.process(folder, "resume.txt", preferences)

    assert stages == ["resume_parsing", "matching", "recommendation"]
    assert json.loads((folder / "retrieval.json").read_text())["job_ids"] == ["job-1"]
    assert json.loads((folder / "shortlist.jsonl").read_text())["job_id"] == "job-1"
    assert client.get(f"/runs/{run_id}").json()["status"] == "complete"
    assert client.get(f"/runs/{run_id}/result").json()["jobs"] == [{"job_id": "job-1"}]
