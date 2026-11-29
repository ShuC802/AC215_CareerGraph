"""Import archived Tracker observations and prepare one current recommendation pool."""
from __future__ import annotations

from collections import Counter
from datetime import date, timedelta
import re
import uuid

from .contract import adapt, stable_id
from .ingest import _load_export, ingest, jsonl, read_jsonl, validate_export
from .preprocessing import check_jds, classify_title, finalize_preprocessing, screen_titles
from .source_enrichment import refresh_source_jds


def import_history(store, from_date: str, through_date: str, *, history_id: str | None = None,
                   prepare_current: bool = False, use_current_pool: bool = False) -> dict:
    """Historical rows remain observations; only the current preprocessing queue is recommendable."""
    if through_date == "latest":
        through_date = max(match.group(1) for key in store.list_keys("exports")
            if (match := re.fullmatch(r"exports/tracker-(\d{4}-\d{2}-\d{2})/manifest.json", key)))
    start, end = date.fromisoformat(from_date), date.fromisoformat(through_date)
    history_id = history_id or f"seed_{start:%Y%m%d}_{end:%Y%m%d}_{uuid.uuid4().hex[:8]}"
    root = f"history/{history_id}"
    previous_generation = store.generation("history/current.json")
    catalog, versions, days = {}, {}, []
    day = start
    while day <= end:
        stamp = day.isoformat()
        tracker_run = "tracker-" + stamp
        _, manifest, rows = _load_export(store, tracker_run)
        observations = {}
        for row in rows:
            scope, role = classify_title(row["title"])
            job_id = stable_id(row)
            if scope != "target" and job_id not in catalog:
                continue
            job = adapt(row, "snap_" + stamp)
            poll_status = manifest["companies"][job["company"]]
            observation = {"job_id": job_id, "observed_on": stamp,
                "exported_at": manifest["exported_at"], "tracker_run_id": tracker_run,
                "company": job["company"], "title": job["title"], "location": job["location"],
                "source_status": job["source_status"], "company_poll_status": poll_status,
                "content_hash": job["content_hash"], "scope": scope, "role_family": role}
            observations[job_id] = observation
            prior = catalog.get(job_id)
            catalog[job_id] = {**job, "first_observed_on": prior["first_observed_on"] if prior else stamp,
                "last_observed_on": stamp, "observation_count":
                    prior["observation_count"] + int(prior["last_observed_on"] != stamp) if prior else 1,
                "company_poll_status": poll_status, "scope": scope, "role_family": role}
            version_id = (job_id, job["content_hash"])
            earlier = versions.get(version_id)
            versions[version_id] = {"job_id": job_id, "content_hash": job["content_hash"],
                "description_text": job["description_text"],
                "first_observed_on": earlier["first_observed_on"] if earlier else stamp,
                "last_observed_on": stamp}
        key = f"{root}/observations/{stamp}.jsonl"
        values = sorted(observations.values(), key=lambda row: row["job_id"])
        store.write_bytes(key, jsonl(values))
        days.append({"date": stamp, "tracker_run_id": tracker_run, "exported_at": manifest["exported_at"],
            "source_manifest_key": f"exports/{tracker_run}/manifest.json", "source_sha256": manifest["jobs_sha256"],
            "export_rows": manifest["job_count"], "observations_key": key, "observation_count": len(values),
            "source_status_counts": dict(Counter(row["source_status"] for row in values)),
            "company_poll_status_counts": dict(Counter(row["company_poll_status"] for row in values)),
            "scope_counts": dict(Counter(row["scope"] for row in values))})
        print(f"Imported {stamp}: {len(values)} observations; {len(catalog)} unique jobs", flush=True)
        del rows
        day += timedelta(days=1)
    catalog_key, versions_key = f"{root}/catalog.jsonl", f"{root}/versions.jsonl"
    store.write_bytes(catalog_key, jsonl(sorted(catalog.values(), key=lambda row: row["job_id"])))
    store.write_bytes(versions_key, jsonl([versions[key] for key in sorted(versions)]))
    store.write_json(f"{root}/days.json", days)
    result = {"history_id": history_id, "from_date": from_date, "through_date": through_date,
        "day_count": len(days), "unique_jobs": len(catalog), "unique_job_content_versions": len(versions),
        "observation_count": sum(row["observation_count"] for row in days),
        "catalog_key": catalog_key, "versions_key": versions_key, "days_key": f"{root}/days.json",
        "history_semantics": "Tracker export observations with original poll status; not reconstructed ATS lifecycle"}
    if prepare_current or use_current_pool:
        if use_current_pool:
            pointer = store.read_json("prepared/current.json")
            run_id, tracker_run = pointer["run_id"], pointer["tracker_run_id"]
            summary = store.read_json(pointer["summary_key"])
        else:
            run_id = "history_current_" + history_id
            tracker_run = "tracker-" + through_date
            validate_export(store, tracker_run, run_id)
            ingest(store, tracker_run, run_id)
            screen_titles(store, run_id)
            refresh_source_jds(store, run_id)
            check_jds(store, run_id)
            summary = finalize_preprocessing(store, run_id)
        queue = read_jsonl(store.read_bytes(summary["parse_queue_key"]))
        pool_key = f"{root}/current_pool.jsonl"
        store.write_bytes(pool_key, jsonl(queue))
        result["current_pool"] = {"run_id": run_id, "tracker_run_id": tracker_run,
            "prepared_summary_key": f"runs/{run_id}/summary.json", "parse_queue_key": summary["parse_queue_key"],
            "pool_key": pool_key, "job_count": len(queue), "quality": summary["quality"],
            "as_of": summary["as_of"], "historical_jobs_in_pool": sum(job["job_id"] in catalog for job in queue)}
    manifest_key = f"{root}/manifest.json"
    result["manifest_key"] = manifest_key
    store.write_json(manifest_key, result)
    store.compare_and_swap_json("history/current.json", {"history_id": history_id, "manifest_key": manifest_key},
                                previous_generation)
    return result
