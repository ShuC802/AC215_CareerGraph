"""Unit tests for the SQLite job/parse store (shared/job_store.py)."""

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "shared"))
sys.path.insert(0, str(REPO / "schemas"))
import job_store  # noqa: E402
from models import JDRequirements  # noqa: E402

JOBS = REPO / "data" / "jobs" / "job.json"
JDS = REPO / "data" / "processed" / "jd_requirements.jsonl"


def first_parse(job_id: str) -> JDRequirements:
    for line in JDS.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["job_id"] == job_id:
            return JDRequirements.model_validate(row)
    raise LookupError(job_id)


def test_import_snapshot_is_idempotent_and_counts_jobs(tmp_path):
    db = job_store.connect(tmp_path / "store.sqlite")
    snapshot_id, count = job_store.import_snapshot(db, JOBS)
    assert count == 239
    assert job_store.import_snapshot(db, JOBS) == (snapshot_id, count)  # same file: no duplicate rows
    assert db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 239


def test_snapshot_id_cannot_be_reused_for_different_content(tmp_path):
    db = job_store.connect(tmp_path / "store.sqlite")
    job_store.import_snapshot(db, JOBS)
    jobs = json.loads(JOBS.read_text(encoding="utf-8"))
    changed = tmp_path / "jobs.json"
    changed.write_text(json.dumps(jobs[:5]), encoding="utf-8")  # same snapshot_id, different file
    with pytest.raises(ValueError, match="different file content"):
        job_store.import_snapshot(db, changed)


def test_load_jobs_rejects_a_wrong_content_hash(tmp_path):
    job = json.loads(JOBS.read_text(encoding="utf-8"))[0]
    job["content_hash"] = "sha256:" + "0" * 64
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([job]), encoding="utf-8")
    with pytest.raises(ValueError, match="content_hash"):
        job_store.load_jobs(bad)


def test_saved_parse_round_trip(tmp_path):
    db = job_store.connect(tmp_path / "store.sqlite")
    job_store.import_snapshot(db, JOBS)
    job = job_store.load_jobs(JOBS)[0]
    parse = first_parse(job.job_id)
    assert job_store.saved_parse(db, job, parse.parser_version, "test-model") is None
    job_store.save_parse(db, job, parse, model="test-model")
    again = job_store.saved_parse(db, job, parse.parser_version, "test-model")
    assert again is not None and again.model_dump() == parse.model_dump()


def test_save_parse_rejects_a_parse_for_another_job(tmp_path):
    db = job_store.connect(tmp_path / "store.sqlite")
    job_store.import_snapshot(db, JOBS)
    jobs = job_store.load_jobs(JOBS)
    with pytest.raises(ValueError, match="does not match"):
        job_store.save_parse(db, jobs[0], first_parse(jobs[1].job_id), model="test-model")
