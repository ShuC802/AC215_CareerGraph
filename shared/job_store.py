"""Import immutable job snapshots and persist JD parsing results in SQLite.

The original job.json remains the source artifact. This database is a queryable
copy plus derived parser output; it can be rebuilt from the snapshots.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "schemas"))
from models import JDRequirements, Job  # noqa: E402


def connect(path: Path) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS snapshots (
            snapshot_id TEXT PRIMARY KEY,
            source_file_sha256 TEXT NOT NULL,
            job_count INTEGER NOT NULL,
            imported_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS jobs (
            snapshot_id TEXT NOT NULL REFERENCES snapshots(snapshot_id),
            job_id TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            role_family TEXT NOT NULL,
            level TEXT NOT NULL,
            source_ats TEXT NOT NULL,
            source_job_id TEXT NOT NULL,
            raw_json TEXT NOT NULL,
            PRIMARY KEY (snapshot_id, job_id)
        );
        CREATE INDEX IF NOT EXISTS jobs_by_filter
            ON jobs(snapshot_id, role_family, level);
        CREATE TABLE IF NOT EXISTS jd_parses (
            snapshot_id TEXT NOT NULL,
            job_id TEXT NOT NULL,
            parser_version TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            model TEXT NOT NULL,
            parsed_at TEXT NOT NULL,
            requirements_json TEXT NOT NULL,
            PRIMARY KEY (snapshot_id, job_id, parser_version, model),
            FOREIGN KEY (snapshot_id, job_id) REFERENCES jobs(snapshot_id, job_id)
        );
        CREATE INDEX IF NOT EXISTS jd_parses_by_content
            ON jd_parses(job_id, content_hash, parser_version, model);
    """)
    return db


def load_jobs(path: Path) -> list[Job]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list) or not data:
        raise ValueError("Input must be a nonempty job array or one job object")
    jobs = [Job.model_validate(item) for item in data]
    if len({job.job_id for job in jobs}) != len(jobs):
        raise ValueError("Duplicate job_id in snapshot")
    for job in jobs:
        expected = "sha256:" + hashlib.sha256(job.description_text.encode("utf-8")).hexdigest()
        if job.content_hash != expected:
            raise ValueError(f"Incorrect description content_hash for {job.job_id}")
    return jobs


def import_snapshot(db: sqlite3.Connection, path: Path) -> tuple[str, int]:
    path = Path(path)
    jobs = load_jobs(path)
    snapshot_ids = {job.snapshot_id for job in jobs}
    if len(snapshot_ids) != 1:
        raise ValueError("Each input file must contain exactly one snapshot_id")
    snapshot_id = next(iter(snapshot_ids))
    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    existing = db.execute(
        "SELECT source_file_sha256 FROM snapshots WHERE snapshot_id = ?", (snapshot_id,)
    ).fetchone()
    if existing:
        if existing["source_file_sha256"] != file_hash:
            raise ValueError(f"Snapshot {snapshot_id} already exists with different file content")
        return snapshot_id, len(jobs)
    now = datetime.now(timezone.utc).isoformat()
    with db:
        db.execute(
            "INSERT INTO snapshots VALUES (?, ?, ?, ?)",
            (snapshot_id, file_hash, len(jobs), now),
        )
        db.executemany(
            "INSERT INTO jobs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [(
                job.snapshot_id, job.job_id, job.content_hash, job.role_family,
                job.level, job.source.ats, job.source.source_job_id,
                job.model_dump_json(),
            ) for job in jobs],
        )
    return snapshot_id, len(jobs)


def saved_parse(db: sqlite3.Connection, job: Job, parser_version: str, model: str) -> JDRequirements | None:
    row = db.execute(
        """SELECT requirements_json FROM jd_parses
           WHERE snapshot_id = ? AND job_id = ? AND parser_version = ?
             AND content_hash = ? AND model = ?""",
        (job.snapshot_id, job.job_id, parser_version, job.content_hash, model),
    ).fetchone()
    if row:
        return JDRequirements.model_validate_json(row["requirements_json"])
    # An unchanged description may reuse an earlier parse, but only within the
    # same job_id and parser version. Copy it under the new snapshot identity.
    row = db.execute(
        """SELECT requirements_json, model FROM jd_parses
           WHERE job_id = ? AND content_hash = ? AND parser_version = ? AND model = ?
           ORDER BY parsed_at DESC LIMIT 1""",
        (job.job_id, job.content_hash, parser_version, model),
    ).fetchone()
    if row:
        result = JDRequirements.model_validate_json(row["requirements_json"])
        result.snapshot_id = job.snapshot_id
        save_parse(db, job, result, model=row["model"])
        return result
    return None


def save_parse(db: sqlite3.Connection, job: Job, result: JDRequirements, *, model: str) -> None:
    if result.job_id != job.job_id or result.snapshot_id != job.snapshot_id:
        raise ValueError("Parsed result does not match the job snapshot")
    if result.check_quotes(job.description_text):
        raise ValueError("Parsed result contains quotes absent from the source JD")
    with db:
        db.execute(
            """INSERT INTO jd_parses VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(snapshot_id, job_id, parser_version, model) DO UPDATE SET
                 content_hash=excluded.content_hash,
                 parsed_at=excluded.parsed_at, requirements_json=excluded.requirements_json""",
            (job.snapshot_id, job.job_id, result.parser_version, job.content_hash,
             model, datetime.now(timezone.utc).isoformat(), result.model_dump_json()),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    with connect(args.db) as db:
        snapshot, count = import_snapshot(db, args.input)
    print(f"Imported {count} jobs from {snapshot} into {args.db}")


if __name__ == "__main__":
    main()
