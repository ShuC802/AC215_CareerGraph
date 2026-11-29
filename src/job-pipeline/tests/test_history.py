"""Cross-date deduplication, original observation dates, and current-pool handoff."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from careergraph_jobs import history  # noqa: E402
from careergraph_jobs.contract import sha256  # noqa: E402
from careergraph_jobs.ingest import jsonl, read_jsonl  # noqa: E402
from careergraph_jobs.storage import ObjectStore  # noqa: E402


def export(store, day, description, *, title="Data Scientist", poll="success"):
    run = "tracker-" + day
    rows = [{"company": "Example", "provider": "greenhouse", "requisition_id": "one",
        "title": title, "location": "Boston", "official_url": "https://example.com/one",
        "description": description, "status": "OPEN", "first_seen_at": None}]
    raw = jsonl(rows)
    key = f"exports/{run}/jobs.jsonl"
    store.write_bytes(key, raw)
    store.write_json(f"exports/{run}/manifest.json", {"run_id": run, "exported_at": day + "T22:00:00+00:00",
        "jobs_key": key, "jobs_sha256": sha256(raw), "job_count": 1,
        "companies": {"Example": poll, "Other": "success"}})
    store.write_json("exports/latest.json", {"run_id": run}, create_only=False)


def test_history_keeps_dates_and_poll_status_without_inventing_active_jobs(tmp_path):
    store = ObjectStore(str(tmp_path))
    export(store, "2026-11-06", "First JD")
    export(store, "2026-11-07", "First JD")
    export(store, "2026-11-08", "Changed JD", title="Senior Data Scientist", poll="failed")
    result = history.import_history(store, "2026-11-06", "latest", history_id="test")
    assert (result["day_count"], result["unique_jobs"], result["unique_job_content_versions"]) == (3, 1, 2)
    assert result["observation_count"] == 3
    job = read_jsonl(store.read_bytes(result["catalog_key"]))[0]
    assert (job["first_observed_on"], job["last_observed_on"]) == ("2026-11-06", "2026-11-08")
    assert job["first_seen_at"] is None and job["description_text"] == "Changed JD"
    assert job["scope"] == "excluded_senior" and job["company_poll_status"] == "failed"
    observation = read_jsonl(store.read_bytes("history/test/observations/2026-11-08.jsonl"))[0]
    assert observation["company_poll_status"] == "failed"
    assert "current_pool" not in result


def test_current_pool_uses_existing_preprocessing_stages(tmp_path, monkeypatch):
    store = ObjectStore(str(tmp_path))
    export(store, "2026-11-06", "Original Tracker JD")
    calls = []
    for name in ["validate_export", "ingest", "screen_titles", "refresh_source_jds", "check_jds"]:
        monkeypatch.setattr(history, name, lambda *args, name=name: calls.append(name))

    def finalize(store, run_id):
        calls.append("finalize_preprocessing")
        key = f"runs/{run_id}/parse_queue.jsonl"
        store.write_bytes(key, jsonl([{"job_id": "official-one", "description_text": "Official current JD"}]))
        return {"parse_queue_key": key, "as_of": "2026-11-28T22:00:00+00:00", "quality": {"status": "healthy"}}

    monkeypatch.setattr(history, "finalize_preprocessing", finalize)
    result = history.import_history(store, "2026-11-06", "2026-11-06", history_id="test", prepare_current=True)
    assert calls == ["validate_export", "ingest", "screen_titles", "refresh_source_jds", "check_jds", "finalize_preprocessing"]
    assert read_jsonl(store.read_bytes(result["current_pool"]["pool_key"]))[0]["description_text"] == "Official current JD"
    assert store.read_json("history/current.json")["manifest_key"] == result["manifest_key"]


def test_attach_current_pool_reuses_the_daily_preprocessing_result(tmp_path, monkeypatch):
    store = ObjectStore(str(tmp_path))
    export(store, "2026-11-06", "Original Tracker JD")
    store.write_json("prepared/current.json", {"run_id": "daily", "tracker_run_id": "tracker-2026-11-06",
        "summary_key": "runs/daily/summary.json"})
    store.write_json("runs/daily/summary.json", {"parse_queue_key": "runs/daily/parse_queue.jsonl",
        "as_of": "2026-11-06T23:00:00+00:00", "quality": {"status": "healthy"}})
    store.write_bytes("runs/daily/parse_queue.jsonl", jsonl([{"job_id": "ready", "description_text": "Official JD"}]))
    monkeypatch.setattr(history, "refresh_source_jds", lambda *args: pytest.fail("Existing pool must not be fetched again"))
    result = history.import_history(store, "2026-11-06", "2026-11-06", history_id="test", use_current_pool=True)
    assert result["current_pool"]["run_id"] == "daily"
    assert read_jsonl(store.read_bytes(result["current_pool"]["pool_key"]))[0]["description_text"] == "Official JD"
