"""worker.py: the Cloud Tasks entry point (POST /process/{run_id}) for a serverless setup.

Kubernetes does not use it (each API pod processes its own runs), but it shares the run store
format, so it is kept working: it must refuse unknown runs, finish a queued run, and not redo a
run that is already complete.
"""

import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src" / "api-service"))
import app as api  # noqa: E402
import retrieve  # noqa: E402
import worker  # noqa: E402
from careergraph_jobs.storage import ObjectStore  # noqa: E402

RUN_ID = "a" * 32


@pytest.fixture
def store(monkeypatch, tmp_path):
    store = ObjectStore(str(tmp_path / "store"))
    monkeypatch.setenv("CAREERGRAPH_OFFLINE", "1")
    monkeypatch.delenv("RETRIEVAL_DATABASE_URL", raising=False)
    monkeypatch.setattr(api, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(worker, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(api, "RUN_STORE", store)
    monkeypatch.setattr(worker, "RUN_STORE", store)
    monkeypatch.setattr(retrieve, "embed", lambda *a, **k: pytest.fail("offline mode must not embed"))
    return store


def queue(store: ObjectStore) -> None:
    """What the API writes before it hands a run to Cloud Tasks."""
    store.write_bytes(f"resume-runs/{RUN_ID}/resume.txt", api.SAMPLE.read_bytes())
    store.write_json(f"resume-runs/{RUN_ID}/preferences.json", {"role_families": ["DS"], "levels": ["new_grad"]})
    store.write_json(f"resume-runs/{RUN_ID}/request.json",
                     {"run_id": RUN_ID, "input_name": "resume.txt", "release_id": "legacy_baseline"})
    store.write_json(f"resume-runs/{RUN_ID}/status.json", {"run_id": RUN_ID, "status": "queued", "stage": "queued"})


def test_without_a_run_store_the_worker_refuses(monkeypatch):
    monkeypatch.setattr(worker, "RUN_STORE", None)
    assert TestClient(worker.app).post(f"/process/{RUN_ID}").status_code == 503


@pytest.mark.parametrize("run_id", ["not-a-run", "b" * 32])
def test_unknown_runs_are_404(store, run_id):
    assert TestClient(worker.app).post(f"/process/{run_id}").status_code == 404


def test_a_queued_run_is_processed_once(store):
    queue(store)
    client = TestClient(worker.app)
    started = time.time()
    reply = client.post(f"/process/{RUN_ID}")
    assert reply.status_code == 200, reply.text
    assert reply.json() == {"run_id": RUN_ID, "status": "complete", "release_id": "legacy_baseline"}
    assert store.read_json(f"resume-runs/{RUN_ID}/status.json")["status"] == "complete"
    assert store.read_json(f"resume-runs/{RUN_ID}/result.json")["jobs"]
    assert time.time() - started < 120

    again = client.post(f"/process/{RUN_ID}")          # Cloud Tasks may deliver a task twice
    assert again.json() == {"run_id": RUN_ID, "status": "complete", "reused": True}


def test_a_failed_run_returns_500_so_cloud_tasks_retries(store, monkeypatch):
    queue(store)
    def crash(folder, stage, args):
        raise RuntimeError("boom")
    monkeypatch.setattr(api, "command", crash)
    reply = TestClient(worker.app).post(f"/process/{RUN_ID}")
    assert reply.status_code == 500
    status = store.read_json(f"resume-runs/{RUN_ID}/status.json")
    assert status["status"] == "failed" and status["message"] == "boom"
