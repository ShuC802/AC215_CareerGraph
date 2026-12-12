"""Integration test: one sample-resume request through the real pipeline in offline demo mode.

API -> demo resume profile -> BM25 shortlist -> matcher (subprocess, --offline) ->
recommender (subprocess) -> result cards. No cloud credentials or network calls are used.
"""

import json
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src" / "api-service"))
import app as api  # noqa: E402
import retrieve  # noqa: E402

ACTIONS = {"apply", "reframe", "build", "needs_review"}


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("CAREERGRAPH_OFFLINE", "1")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")   # unreachable: any LLM call would fail
    monkeypatch.delenv("RETRIEVAL_DATABASE_URL", raising=False)
    monkeypatch.setattr(api, "RUNS", tmp_path / "runs")

    def fail(*args, **kwargs):
        raise AssertionError("offline mode must not call the embedding API")
    monkeypatch.setattr(retrieve, "embed", fail)
    with TestClient(api.app) as test_client:
        yield test_client


def wait_for(client, run_id, timeout=120):
    deadline = time.time() + timeout
    while time.time() < deadline:
        state = client.get(f"/runs/{run_id}").json()
        if state["status"] in {"complete", "failed"}:
            return state
        time.sleep(0.5)
    raise TimeoutError(run_id)


def test_health_reports_offline_mode(client):
    assert client.get("/health").json() == {"ok": True, "api_version": "progressive-v1", "mode": "offline"}


def test_sample_resume_runs_end_to_end_offline(client):
    created = client.post("/runs", data={"sample_resume": "true", "role_families": ["DA", "DS"],
                                         "levels": ["intern", "new_grad"]})
    assert created.status_code == 202
    run_id = created.json()["run_id"]
    state = wait_for(client, run_id)
    assert state["status"] == "complete", state
    assert state["candidate_count"] == state["matched_count"] > 0

    result = client.get(f"/runs/{run_id}/result").json()
    assert result["phase"] == "complete"
    assert 0 < len(result["jobs"]) <= 8
    assert result["skill_model"]["postings"] == 232   # the related-skills model passed its gate on these jobs
    # Every bullet of the sample resume is listed. Without the AI judge few or no requirements cite one.
    assert len(result["resume"]["lines"]) == 11
    assert all(set(cite["lines"]) <= {line["id"] for line in result["resume"]["lines"]} for cite in result["resume"]["cites"])
    assert len(result["resume"]["jobs"]) == state["matched_count"]
    for card in result["jobs"]:
        assert card["action"] in ACTIONS
        assert card["title"] and card["url"].startswith("http")
        assert isinstance(card["notes"], list)

    folder = api.RUNS / run_id
    assert json.loads((folder / "retrieval.json").read_text(encoding="utf-8"))["mode"] == "offline-bm25"
    # Employer boilerplate never reaches the matcher; what was removed is recorded per run.
    from boilerplate import is_boilerplate
    shortlist = [json.loads(line) for line in (folder / "shortlist.jsonl").read_text(encoding="utf-8").splitlines()
                 if line.strip()]
    assert not any(is_boilerplate(r["source_quote"]) for jd in shortlist for r in jd["requirements"])
    removed = json.loads((folder / "boilerplate_removed.json").read_text(encoding="utf-8"))
    assert removed["version"].startswith("boilerplate-filter-")
    profile = json.loads((folder / "profile" / "resume_profile.json").read_text(encoding="utf-8"))
    assert profile["resume_id"] == run_id


def test_same_request_reuses_the_saved_offline_result(client):
    data = {"sample_resume": "true", "role_families": ["DE"], "levels": ["new_grad"]}
    first = client.post("/runs", data=data).json()
    assert wait_for(client, first["run_id"])["status"] == "complete"
    again = client.post("/runs", data=data).json()
    assert again == {"run_id": first["run_id"], "status": "complete", "reused": True}


def test_uploads_are_refused_in_offline_mode(client):
    response = client.post("/runs", data={"role_families": ["DS"], "levels": ["intern"]},
                           files={"resume_file": ("resume.pdf", b"%PDF-1.7 minimal", "application/pdf")})
    assert response.status_code == 422
    assert "offline demo mode" in response.json()["detail"]


@pytest.mark.parametrize("setting, project, expected", [
    ("1", "my-project", True),        # forced on
    ("auto", "", True),               # Compose default without a GCP project
    ("auto", "my-project", False),    # Compose default with a GCP project
    ("", "", False),                  # unset: normal pipeline
    ("0", "", False),
])
def test_offline_mode_setting(monkeypatch, setting, project, expected):
    monkeypatch.setenv("CAREERGRAPH_OFFLINE", setting)
    monkeypatch.setenv("GCP_PROJECT_ID", project)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    assert api.offline_mode() is expected


def test_shared_run_store_lets_any_replica_answer(client, monkeypatch, tmp_path):
    """Kubernetes runs several API pods. The pod that did the work keeps files on its own disk,
    but status and results are mirrored to the shared run store, so another pod (simulated here
    by deleting the local run folder) still answers the poll and returns the result."""
    import shutil
    from careergraph_jobs.storage import ObjectStore

    store = ObjectStore(str(tmp_path / "shared-store"))
    monkeypatch.setattr(api, "RUN_STORE", store)
    monkeypatch.delenv("CAREERGRAPH_TASKS_QUEUE", raising=False)
    created = client.post("/runs", data={"sample_resume": "true", "role_families": ["DS"],
                                         "levels": ["new_grad"]})
    assert created.status_code == 202
    run_id = created.json()["run_id"]
    assert wait_for(client, run_id)["status"] == "complete"

    shutil.rmtree(api.RUNS / run_id)   # "another pod": nothing on local disk
    assert client.get(f"/runs/{run_id}").json()["status"] == "complete"
    result = client.get(f"/runs/{run_id}/result").json()
    assert result["phase"] == "complete" and result["jobs"]
    assert store.exists(f"resume-runs/{run_id}/resume.txt")   # the input is stored too


def test_a_failed_run_is_visible_from_any_replica(client, monkeypatch, tmp_path):
    """If a stage crashes on the pod doing the work, the poll on another pod must say "failed"
    (not hang at "running" forever), and the result route must not pretend there are cards."""
    import shutil
    from careergraph_jobs.storage import ObjectStore

    store = ObjectStore(str(tmp_path / "shared-store"))
    monkeypatch.setattr(api, "RUN_STORE", store)
    monkeypatch.delenv("CAREERGRAPH_TASKS_QUEUE", raising=False)

    def crash(folder, stage, args):
        raise RuntimeError(f"{stage} exited with code 1; see {stage}.log")
    monkeypatch.setattr(api, "command", crash)

    run_id = client.post("/runs", data={"sample_resume": "true", "role_families": ["DS"],
                                        "levels": ["new_grad"]}).json()["run_id"]
    assert wait_for(client, run_id)["status"] == "failed"
    shutil.rmtree(api.RUNS / run_id)
    state = client.get(f"/runs/{run_id}").json()
    assert state["status"] == "failed" and "matching exited" in state["message"]
    result = client.get(f"/runs/{run_id}/result")
    assert result.status_code == 200 and result.json()["phase"] != "complete"   # shortlist only, no verdicts
