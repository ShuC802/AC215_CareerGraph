"""Export the Tracker SQLite handoff after a poll, including source health."""

from __future__ import annotations

import gzip
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .contract import sha256
from .ingest import jsonl
from .storage import ObjectStore


def export_tracker(store: ObjectStore, db_path: Path, tracker_run_id: str, poll_started_at: str) -> dict:
    db = sqlite3.connect(db_path)
    db.row_factory = sqlite3.Row
    try:
        companies = db.execute("SELECT id, name, provider FROM companies WHERE active=1").fetchall()
        if not companies:
            raise ValueError("Tracker has no active companies")
        health = {}
        for company in companies:
            latest = db.execute("SELECT started_at, success FROM poll_runs WHERE company_id=? "
                                "ORDER BY id DESC LIMIT 1", (company["id"],)).fetchone()
            health[company["name"]] = ("success" if latest and latest["started_at"] >= poll_started_at
                                        and latest["success"] else "failed")
        rows = []
        for row in db.execute("SELECT j.*, c.name AS company, c.provider AS provider "
                              "FROM jobs j JOIN companies c ON c.id=j.company_id WHERE c.active=1 "
                              "ORDER BY c.name, j.requisition_id"):
            rows.append({"company": row["company"], "provider": row["provider"],
                         "requisition_id": row["requisition_id"],
                         "source_listing_id": row["source_listing_id"],
                         "title": row["title"], "location": row["location"],
                         "official_url": row["official_url"], "description": row["description"],
                         "official_created_at": row["official_created_at"],
                         "official_updated_at": row["official_updated_at"],
                         "first_seen_at": row["first_seen_at"], "last_seen_at": row["last_seen_at"],
                         "status": row["status"]})
    finally:
        db.close()
    if not rows:
        raise ValueError("Tracker database has no job rows")
    raw = gzip.compress(jsonl(rows), mtime=0)
    jobs_key = f"exports/{tracker_run_id}/jobs.jsonl.gz"
    manifest_key = f"exports/{tracker_run_id}/manifest.json"
    if store.exists(manifest_key):
        return store.read_json(manifest_key)
    store.write_bytes(jobs_key, raw)
    manifest = {"run_id": tracker_run_id, "exported_at": datetime.now(timezone.utc).isoformat(),
                "poll_started_at": poll_started_at, "jobs_key": jobs_key,
                "jobs_sha256": sha256(raw), "job_count": len(rows), "companies": health}
    store.write_json(manifest_key, manifest)
    store.write_json("exports/latest.json", {"run_id": tracker_run_id}, create_only=False)
    return manifest
