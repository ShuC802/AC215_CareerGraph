from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "cloud"))

from careergraph_jobs.export_tracker import export_tracker
from careergraph_jobs.ingest import ingest
from careergraph_jobs.indexing import index_run
from careergraph_jobs.parsing import audit_run, parse_legacy_run as parse_run
from careergraph_jobs.publish import publish
from careergraph_jobs.storage import ObjectStore
from tracker_export_producer import export as produce_tracker_export


def tracker_db(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE companies(id INTEGER PRIMARY KEY, name TEXT, provider TEXT, active INTEGER);
        CREATE TABLE jobs(company_id INTEGER, requisition_id TEXT, source_listing_id TEXT,
            title TEXT, location TEXT, official_url TEXT, description TEXT,
            official_created_at TEXT, official_updated_at TEXT, first_seen_at TEXT,
            last_seen_at TEXT, status TEXT);
        CREATE TABLE poll_runs(id INTEGER PRIMARY KEY, company_id INTEGER, started_at TEXT,
            success INTEGER);
        INSERT INTO companies VALUES (1, 'Example', 'greenhouse', 1);
        INSERT INTO poll_runs VALUES (1, 1, '2026-11-05T12:00:00+00:00', 1);
        INSERT INTO jobs VALUES
            (1, 'a', NULL, 'Data Engineer Intern', 'New York', 'https://example.com/a',
             'Requirements:\nExperience with Python\nExperience with SQL', NULL, NULL,
             '2026-11-05', '2026-11-05', 'OPEN'),
            (1, 'b', NULL, 'Data Scientist Intern', 'Boston', 'https://example.com/b',
             'Requirements:\nExperience with R', NULL, NULL,
             '2026-11-05', '2026-11-05', 'OPEN');
    """)
    db.commit()
    return db


def run_stages(store: ObjectStore, tracker_run: str, run_id: str, embed_calls: list[str]) -> dict:
    ingest(store, tracker_run, run_id)
    parse_run(store, run_id, "fake-model")
    audit_run(store, run_id, "fake-model", auditor=lambda ignored, model: [])

    def fake_embed(value, task, project, title):
        embed_calls.append(title)
        return [0.1] * 768, {}

    index_run(store, run_id, embedder=fake_embed, project="test-project")
    return publish(store, run_id)


def test_two_runs_reuse_unchanged_jd_and_vectors(tmp_path: Path):
    store = ObjectStore(str(tmp_path / "objects"))
    db = tracker_db(tmp_path / "tracker.sqlite")
    db.close()
    export_tracker(store, tmp_path / "tracker.sqlite", "tracker1", "2026-11-05T11:00:00+00:00")
    calls = []
    first = run_stages(store, "tracker1", "run1", calls)
    assert first["indexed_job_count"] == 2
    assert len(calls) == 2

    db = sqlite3.connect(tmp_path / "tracker.sqlite")
    db.execute("UPDATE jobs SET description=? WHERE requisition_id='a'",
               ("Requirements:\nExperience with Python\nExperience with SQL\nExperience with Go",))
    db.execute("INSERT INTO poll_runs VALUES (2, 1, '2026-11-06T12:00:00+00:00', 1)")
    db.commit()
    db.close()
    export_tracker(store, tmp_path / "tracker.sqlite", "tracker2", "2026-11-06T11:00:00+00:00")
    second = run_stages(store, "tracker2", "run2", calls)
    assert second["indexed_job_count"] == 2
    assert len(calls) == 3
    assert store.read_json("runs/run2/ingest.json")["change_counts"] == {"jd_changed": 1, "unchanged": 1}
    statuses = [json.loads(line) for line in store.read_bytes("releases/run2/status.jsonl").splitlines()]
    assert {row["status"] for row in statuses} == {"indexed"}


def test_missing_jd_is_accounted_but_not_indexed(tmp_path: Path):
    store = ObjectStore(str(tmp_path / "objects"))
    db = tracker_db(tmp_path / "tracker.sqlite")
    db.execute("UPDATE jobs SET description='' WHERE requisition_id='b'")
    db.commit()
    db.close()
    export_tracker(store, tmp_path / "tracker.sqlite", "tracker1", "2026-11-05T11:00:00+00:00")
    release = run_stages(store, "tracker1", "run1", [])
    assert release["open_job_count"] == 2
    assert release["indexed_job_count"] == 1
    assert release["status_counts"] == {"indexed": 1, "missing_jd": 1}


def test_all_failed_company_polls_reject_incomplete_export(tmp_path: Path):
    store = ObjectStore(str(tmp_path / "objects"))
    db = tracker_db(tmp_path / "tracker.sqlite")
    db.close()
    export_tracker(store, tmp_path / "tracker.sqlite", "tracker1", "2026-11-05T11:00:00+00:00")
    run_stages(store, "tracker1", "run1", [])
    db = sqlite3.connect(tmp_path / "tracker.sqlite")
    db.execute("DELETE FROM jobs")
    db.execute("INSERT INTO poll_runs VALUES (2, 1, '2026-11-06T12:00:00+00:00', 0)")
    db.commit()
    db.close()
    # With no successful company poll, this export cannot advance any snapshot.
    from careergraph_jobs.contract import sha256
    from careergraph_jobs.ingest import jsonl
    raw = jsonl([{"company": "Example", "provider": "greenhouse", "requisition_id": "bad",
                  "title": "Incomplete", "location": "", "official_url": "https://example.com/bad",
                  "description": "", "status": "OPEN"}])
    store.write_bytes("exports/tracker2/jobs.jsonl", raw)
    store.write_json("exports/tracker2/manifest.json", {"run_id": "tracker2", "jobs_key": "exports/tracker2/jobs.jsonl",
                     "jobs_sha256": sha256(raw), "job_count": 1, "companies": {"Example": "failed"}})
    with pytest.raises(ValueError, match="no successful company poll"):
        ingest(store, "tracker2", "run2")
    assert not store.exists("runs/run2/ingest.json")


def test_tracker_producer_contract_matches_ingest(tmp_path: Path):
    db = tracker_db(tmp_path / "tracker.sqlite")
    db.close()
    output = tmp_path / "handoff"
    manifest = produce_tracker_export(tmp_path / "tracker.sqlite", output, "tracker1",
                                      "2026-11-05T11:00:00+00:00")
    assert manifest["companies"] == {"Example": "success"}
    summary = ingest(ObjectStore(str(output)), "latest", "run1")
    assert summary["job_count"] == 2
