"""Publish one consistent jobs/parses/vectors release after validating coverage."""

from __future__ import annotations

import json
from collections import Counter

from .contract import sha256
from .ingest import jsonl, read_jsonl
from .storage import ObjectStore


JOB_FIELDS = {"job_id", "snapshot_id", "source", "company", "title", "location", "role_family",
              "level", "first_seen_at", "posted_at", "description_text", "content_hash"}


def publish(store: ObjectStore, run_id: str) -> dict:
    ingest = store.read_json(f"runs/{run_id}/ingest.json")
    release_id = run_id
    manifest_key = f"releases/{release_id}/manifest.json"
    if store.exists(manifest_key):
        manifest = store.read_json(manifest_key)
        if not store.exists("live/current.json") or store.read_json("live/current.json")["release_id"] != release_id:
            store.compare_and_swap_json("live/current.json", {"release_id": release_id},
                                        ingest["base_release_generation"])
        return manifest
    jobs = read_jsonl(store.read_bytes(ingest["snapshot_key"]))
    catalog, parses, vectors, statuses = [], [], [], []
    for job in jobs:
        job_id = job["job_id"]
        audit = store.read_json(f"runs/{run_id}/audit_status/{job_id}.json")
        index = store.read_json(f"runs/{run_id}/index_status/{job_id}.json")
        status = index["status"]
        if job["source_status"] == "OPEN":
            statuses.append({"job_id": job_id, "jd_hash": job["content_hash"], "status": status,
                             "source_verified": job["source_verified"]})
        if status != "indexed":
            continue
        if audit["status"] != "parsed_ready" or job["source_status"] != "OPEN":
            raise ValueError(f"Invalid indexed status for {job_id}")
        parsed = store.read_json(audit["result_key"])
        vector = store.read_json(index["vector_key"])
        if parsed["job_id"] != job_id or parsed["snapshot_id"] != job["snapshot_id"]:
            raise ValueError(f"Parse identity mismatch: {job_id}")
        if vector["job_id"] != job_id or vector["text_sha256"] != index["text_sha256"]:
            raise ValueError(f"Embedding identity mismatch: {job_id}")
        if any(req["source_quote"] not in job["description_text"] for req in parsed["requirements"]):
            raise ValueError(f"Invalid source quote: {job_id}")
        catalog.append({key: job[key] for key in JOB_FIELDS})
        parses.append(parsed)
        vectors.append({**vector, "snapshot_id": job["snapshot_id"], "content_hash": job["content_hash"]})
    if not catalog:
        raise ValueError("Refusing to publish a release without indexed jobs")
    open_count = sum(job["source_status"] == "OPEN" for job in jobs)
    if len(statuses) != open_count or len(catalog) != len(parses) or len(catalog) != len(vectors):
        raise ValueError("Release accounting mismatch")
    if len({job["job_id"] for job in catalog}) != len(catalog):
        raise ValueError("Duplicate job ID in release")
    jobs_key = f"releases/{release_id}/jobs.json"
    parses_key = f"releases/{release_id}/jd_requirements.jsonl"
    vectors_key = f"releases/{release_id}/job_embeddings.jsonl"
    status_key = f"releases/{release_id}/status.jsonl"
    jobs_data = (json.dumps(catalog, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    parses_data = jsonl(parses)
    vectors_data = jsonl(vectors)
    store.write_bytes(jobs_key, jobs_data)
    store.write_bytes(parses_key, parses_data)
    store.write_bytes(vectors_key, vectors_data)
    store.write_bytes(status_key, jsonl(statuses))
    counts = dict(Counter(row["status"] for row in statuses))
    manifest = {"release_id": release_id, "snapshot_id": ingest["snapshot_id"],
                "tracker_run_id": ingest["tracker_run_id"], "source_snapshot_key": ingest["snapshot_key"],
                "snapshot_key": ingest["snapshot_key"], "jobs_key": jobs_key, "parses_key": parses_key,
                "vectors_key": vectors_key, "status_key": status_key,
                "artifact_sha256": {"jobs": sha256(jobs_data), "parses": sha256(parses_data),
                                    "vectors": sha256(vectors_data)},
                "source_job_count": len(jobs), "open_job_count": open_count,
                "indexed_job_count": len(catalog), "status_counts": counts,
                "failed_companies": ingest["failed_companies"]}
    store.write_json(manifest_key, manifest)
    store.compare_and_swap_json("live/current.json", {"release_id": release_id},
                                ingest["base_release_generation"])
    return manifest
