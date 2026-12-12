"""Integration test: the app reads its jobs from a published release, not the repository baseline.

A small release is written into a local folder with the same layout the cloud pipeline
publishes (scripts/make_local_release.py). The API is pointed at it with
CAREERGRAPH_DATA_STORE and runs one offline sample request end to end.
"""

import importlib.util
import json
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src" / "api-service"))
import app as api  # noqa: E402
import catalog as catalog_module  # noqa: E402
import retrieve  # noqa: E402
import skill_predictions  # noqa: E402
from skill_factor.data import sha256_file as sha256  # noqa: E402  (on sys.path via skill_predictions)

spec = importlib.util.spec_from_file_location("make_local_release", REPO / "scripts" / "make_local_release.py")
make_local_release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_local_release)
PYTHON_JD = {"requirements": [{"source_quote": "Experience with Python and PyTorch"}]}


@pytest.fixture
def store(tmp_path):
    root = tmp_path / "store"
    make_local_release.make_release(root, "test_ds_only", roles={"DS"}, levels={"new_grad"}, limit=12)
    return root


@pytest.fixture
def client(monkeypatch, tmp_path, store):
    monkeypatch.setenv("CAREERGRAPH_OFFLINE", "1")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")   # unreachable: any LLM call would fail
    monkeypatch.setenv("CAREERGRAPH_DATA_STORE", str(store))
    monkeypatch.delenv("CAREERGRAPH_RELEASE_ID", raising=False)
    monkeypatch.delenv("RETRIEVAL_DATABASE_URL", raising=False)
    monkeypatch.setattr(api, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(catalog_module, "REPO", tmp_path)          # downloaded copies go to tmp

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


def release_job_ids(store: Path, release_id: str) -> set[str]:
    jobs = json.loads((store / "releases" / release_id / "jobs.json").read_text(encoding="utf-8"))
    return {job["job_id"] for job in jobs}


def test_catalog_endpoint_reports_the_release(client):
    body = client.get("/catalog").json()
    assert body["release_id"] == "test_ds_only"
    assert body["source"] == "release store"
    assert body["job_count"] == 12
    assert body["counts"] == {"DS": {"new_grad": 12}}


def test_catalog_endpoint_defaults_to_repository_baseline(client, monkeypatch):
    monkeypatch.delenv("CAREERGRAPH_DATA_STORE")
    body = client.get("/catalog").json()
    assert body["release_id"] == "legacy_baseline"
    assert body["job_count"] == 239


def test_request_uses_only_release_jobs_and_pins_the_release(client, store):
    created = client.post("/runs", data={"sample_resume": "true", "role_families": ["DS"],
                                         "levels": ["new_grad"]})
    assert created.status_code == 202
    run_id = created.json()["run_id"]
    state = wait_for(client, run_id)
    assert state["status"] == "complete", state
    assert state["pool_count"] == 12                     # the whole release pool, not 81 baseline DS new-grad jobs

    folder = api.RUNS / run_id
    assert json.loads((folder / "release.json").read_text(encoding="utf-8")) == {"release_id": "test_ds_only"}
    allowed = release_job_ids(store, "test_ds_only")
    result = client.get(f"/runs/{run_id}/result").json()
    assert result["jobs"] and {job["job_id"] for job in result["jobs"]} <= allowed

    # A newer release goes live; the finished run still reads the release it started with.
    make_local_release.make_release(store, "newer", roles={"MLE"}, levels={"new_grad"}, limit=3)
    again = client.get(f"/runs/{run_id}/result").json()
    assert [job["job_id"] for job in again["jobs"]] == [job["job_id"] for job in result["jobs"]]
    assert client.get("/catalog").json()["release_id"] == "newer"


def test_cards_say_when_the_posting_states_no_level(client, store, monkeypatch):
    jobs = sorted(release_job_ids(store, "test_ds_only"))
    unstated = set(jobs[::2])
    make_local_release.make_release(store, "with_levels", roles={"DS"}, levels={"new_grad"}, limit=12,
                                    level_basis={job_id: "unspecified" for job_id in unstated})
    manifest = json.loads((store / "releases" / "with_levels" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["levels_key"] == "releases/with_levels/job_levels.jsonl"
    created = client.post("/runs", data={"sample_resume": "true", "role_families": ["DS"],
                                         "levels": ["new_grad"]})
    assert wait_for(client, created.json()["run_id"])["status"] == "complete"
    cards = client.get(f"/runs/{created.json()['run_id']}/result").json()["jobs"]
    assert cards
    for card in cards:
        assert card["level_basis"] == ("unspecified" if card["job_id"] in unstated else "title")


def test_releases_without_a_levels_file_still_load(client):
    created = client.post("/runs", data={"sample_resume": "true", "role_families": ["DS"],
                                         "levels": ["new_grad"]})
    assert wait_for(client, created.json()["run_id"])["status"] == "complete"
    cards = client.get(f"/runs/{created.json()['run_id']}/result").json()["jobs"]
    assert cards and all(card["level_basis"] is None for card in cards)


def test_roles_missing_from_the_release_return_no_jobs(client):
    created = client.post("/runs", data={"sample_resume": "true", "role_families": ["DE"],
                                         "levels": ["intern"]})
    state = wait_for(client, created.json()["run_id"])
    assert state["status"] == "complete"
    assert state["pool_count"] == 0
    assert client.get(f"/runs/{created.json()['run_id']}/result").json()["jobs"] == []


def test_tampered_release_is_rejected(client, store):
    jobs_file = store / "releases" / "test_ds_only" / "jobs.json"
    jobs_file.write_text(jobs_file.read_text(encoding="utf-8").replace("Data", "Dataa", 1), encoding="utf-8")
    response = client.get("/catalog")
    assert response.status_code == 503
    assert "checksum" in response.json()["detail"]
    assert client.get("/experimental/skill-predictions").status_code == 503


def test_related_skills_are_fitted_on_the_release(client, store):
    make_local_release.make_release(store, "full_copy")   # all baseline jobs, JD file written anew
    catalog = catalog_module.load_catalog_release()
    baseline = sha256(REPO / "data" / "processed" / "jd_requirements.jsonl")
    assert sha256(catalog.jds) != baseline
    assert api.related(PYTHON_JD, catalog)["listed"] == ["python", "pytorch"]
    fits = skill_predictions.predictor.cache_info().misses
    bundle, _ = skill_predictions.predictor(catalog.jobs, catalog.jds)
    assert skill_predictions.predictor.cache_info().misses == fits   # the model the card line used
    assert sha256(catalog.jds) in bundle.provenance.values()
    assert baseline not in bundle.provenance.values()
    assert client.get("/experimental/skill-predictions").json()["fitted_on_sha256"] == bundle.provenance


def test_too_small_release_has_no_related_skills_and_is_checked_once(client):
    checks = skill_predictions.validation.cache_info().misses
    created = client.post("/runs", data={"sample_resume": "true", "role_families": ["DS"],
                                         "levels": ["new_grad"]})
    assert wait_for(client, created.json()["run_id"])["status"] == "complete"
    for _ in range(2):   # each poll builds the cards again
        result = client.get(f"/runs/{created.json()['run_id']}/result").json()
        assert result["jobs"] and all(card["related_skills"] is None for card in result["jobs"])   # no baseline numbers
        assert result["skill_model"] is None
    catalog = catalog_module.load_catalog_release()
    assert api.related(PYTHON_JD, catalog) is None
    # 12 postings: the validation gate cannot run, which counts as a fail, so no model is served.
    report = client.get("/experimental/skill-predictions").json()
    assert report["served"] is False and report["skills"] == []
    assert report["validation"]["passed"] is False and "error" in report["validation"]
    assert client.post("/experimental/skill-predictions", json={"skills": ["python"]}).status_code == 503
    # The failed check is remembered: one check for every card and poll above.
    assert skill_predictions.validation.cache_info().misses == checks + 1


def test_make_release_refuses_overwrite_and_bad_ids(store):
    with pytest.raises(FileExistsError):
        make_local_release.make_release(store, "test_ds_only", roles={"DS"}, limit=1)
    with pytest.raises(ValueError):
        make_local_release.make_release(store, "../escape", limit=1)
    with pytest.raises(ValueError):
        make_local_release.make_release(store, "empty", roles={"XX"})
