"""Ingest one completed Tracker export into an immutable CareerGraph run."""

from __future__ import annotations

import gzip
import json
import re
from collections import Counter
from datetime import datetime, timezone

from .contract import adapt, diff, sha256
from .storage import ObjectStore


def jsonl(rows: list[dict]) -> bytes:
    return ("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)).encode()


def read_jsonl(data: bytes) -> list[dict]:
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


def _load_export(store: ObjectStore, tracker_run_id: str) -> tuple[str, dict, list[dict]]:
    if tracker_run_id == "latest":
        tracker_run_id = store.read_json("exports/latest.json")["run_id"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", tracker_run_id):
        raise ValueError("Invalid Tracker run ID")
    export_manifest = store.read_json(f"exports/{tracker_run_id}/manifest.json")
    if export_manifest["run_id"] != tracker_run_id:
        raise ValueError("Tracker manifest run ID mismatch")
    export_key = export_manifest["jobs_key"]
    if not export_key.startswith(f"exports/{tracker_run_id}/"):
        raise ValueError("Tracker manifest references an object outside its run")
    raw = store.read_bytes(export_key)
    if sha256(raw) != export_manifest["jobs_sha256"]:
        raise ValueError("Tracker export checksum mismatch")
    rows = read_jsonl(gzip.decompress(raw) if export_key.endswith(".gz") else raw)
    if len(rows) != export_manifest["job_count"]:
        raise ValueError("Tracker export row count mismatch")
    if not rows:
        raise ValueError("Refusing an empty Tracker export")
    companies = export_manifest.get("companies")
    if not isinstance(companies, dict) or not companies:
        raise ValueError("Tracker manifest needs per-company poll status")
    if not any(status == "success" for status in companies.values()):
        raise ValueError("Tracker export has no successful company poll")
    return tracker_run_id, export_manifest, rows


def validate_export(store: ObjectStore, tracker_run_id: str, run_id: str) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("Invalid CareerGraph run ID")
    tracker_run_id, manifest, rows = _load_export(store, tracker_run_id)
    result = {"run_id": run_id, "tracker_run_id": tracker_run_id,
              "source_job_count": len(rows), "export_sha256": manifest["jobs_sha256"],
              "source_status_counts": dict(Counter(str(row.get("status", "OPEN")).upper() for row in rows)),
              "empty_description_count": sum(not str(row.get("description") or "").strip() for row in rows),
              "successful_company_count": sum(v == "success" for v in manifest["companies"].values()),
              "failed_company_count": sum(v != "success" for v in manifest["companies"].values())}
    key = f"runs/{run_id}/export_validation.json"
    if store.exists(key):
        if store.read_json(key) != result:
            raise ValueError("Run ID already belongs to a different export")
    else:
        store.write_json(key, result)
    return result


def ingest(store: ObjectStore, tracker_run_id: str, run_id: str) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("Invalid CareerGraph run ID")
    tracker_run_id, export_manifest, rows = _load_export(store, tracker_run_id)
    marker = f"runs/{run_id}/ingest.json"
    if store.exists(marker):
        saved = store.read_json(marker)
        if saved["tracker_run_id"] != tracker_run_id or saved["export_sha256"] != export_manifest["jobs_sha256"]:
            raise ValueError("Run ID already belongs to another Tracker export")
        return saved

    companies = export_manifest["companies"]
    successful = {company for company, status in companies.items() if status == "success"}
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    snapshot_id = f"snap_{stamp}_{run_id}"
    current = {}
    skipped_failed_poll_rows = 0
    for row in rows:
        job = adapt(row, snapshot_id)
        if job["company"] not in companies:
            raise ValueError(f"Missing poll status for {job['company']}")
        if job["company"] not in successful:
            skipped_failed_poll_rows += 1
            continue
        if job["job_id"] in current:
            raise ValueError(f"Duplicate stable job ID: {job['job_id']}")
        current[job["job_id"]] = job

    previous = {}
    prepared_generation = store.generation("prepared/current.json")
    base_generation = store.generation("live/current.json")
    if store.exists("prepared/current.json"):
        prior_snapshot_key = store.read_json("prepared/current.json")["snapshot_key"]
        previous = {row["job_id"]: row for row in read_jsonl(store.read_bytes(prior_snapshot_key))}
    elif store.exists("live/current.json"):
        prior_release = store.read_json("live/current.json")["release_id"]
        prior_manifest = store.read_json(f"releases/{prior_release}/manifest.json")
        previous = {row["job_id"]: row for row in read_jsonl(store.read_bytes(prior_manifest["snapshot_key"]))}
    # A failed company poll cannot supply evidence of a closure or changed JD.
    for job_id, job in previous.items():
        if job["company"] not in successful:
            current[job_id] = {**job, "snapshot_id": snapshot_id, "source_verified": False}
    for job in current.values():
        job.setdefault("source_verified", job["company"] in successful)

    changes = diff(previous, current, successful_companies=successful)
    snapshot_key = f"runs/{run_id}/snapshot.jsonl"
    diff_key = f"runs/{run_id}/diff.jsonl"
    store.write_bytes(snapshot_key, jsonl(list(sorted(current.values(), key=lambda row: row["job_id"]))))
    store.write_bytes(diff_key, jsonl(changes))
    summary = {
        "run_id": run_id, "tracker_run_id": tracker_run_id, "snapshot_id": snapshot_id,
        "export_sha256": export_manifest["jobs_sha256"], "snapshot_key": snapshot_key,
        "diff_key": diff_key, "job_count": len(current), "change_counts": dict(Counter(row["action"] for row in changes)),
        "export_job_count": len(rows), "skipped_failed_poll_rows": skipped_failed_poll_rows,
        "export_status_counts": dict(Counter(str(row.get("status", "OPEN")).upper() for row in rows)),
        "export_empty_description_count": sum(not str(row.get("description") or "").strip() for row in rows),
        "successful_companies": sorted(successful),
        "failed_companies": sorted(set(companies) - successful),
        "base_release_generation": base_generation,
        "base_prepared_generation": prepared_generation,
    }
    store.write_json(marker, summary)
    return summary
