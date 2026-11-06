"""Cheap, source-grounded screening before JD requirement parsing."""

from __future__ import annotations

import re
from collections import Counter

from .contract import sha256
from .ingest import jsonl, read_jsonl
from .storage import ObjectStore


MIN_JD_CHARS = 100  # A quality flag, not proof that an ATS description is complete.
SENIOR_TITLE = re.compile(
    r"\b(?:senior|sr\.?|staff|principal|lead|manager|director|head|"
    r"vice president|vp|architect|supervisor)\b", re.I,
)
MIXED_LEVEL_TITLE = re.compile(
    r"\b(?:i|ii|junior|jr\.?|associate|entry[ -]?level|new grad)[\s/–-]+senior\b"
    r"|\bsenior[\s/–-]+(?:i|ii|junior|jr\.?|associate|entry[ -]?level|new grad)\b",
    re.I,
)
ROLE_TITLES = (
    ("MLE", re.compile(r"\b(?:machine learning|ml)\s+engineer(?:ing)?\b", re.I)),
    ("DE", re.compile(r"\bdata\s+engineer(?:ing)?\b", re.I)),
    ("DS", re.compile(r"\bdata\s+(?:scientist|science)\b", re.I)),
    ("DA", re.compile(r"\bdata\s+(?:analyst|analytics)\b", re.I)),
)


def classify_title(title: str) -> tuple[str, str | None]:
    """Return a role-scope decision, preserving mixed-level titles for parsing."""
    role = next((name for name, pattern in ROLE_TITLES if pattern.search(title)), None)
    if role is None:
        return "excluded_role", None
    if SENIOR_TITLE.search(title) and not MIXED_LEVEL_TITLE.search(title):
        return "excluded_senior", role
    return "target", role


def _snapshot(store: ObjectStore, run_id: str) -> tuple[dict, list[dict]]:
    ingest = store.read_json(f"runs/{run_id}/ingest.json")
    return ingest, read_jsonl(store.read_bytes(ingest["snapshot_key"]))


def _write_once(store: ObjectStore, key: str, data: bytes) -> None:
    if store.exists(key):
        if sha256(store.read_bytes(key)) != sha256(data):
            raise ValueError(f"Immutable artifact differs on retry: {key}")
    else:
        store.write_bytes(key, data)


def screen_titles(store: ObjectStore, run_id: str) -> dict:
    """Only title and source status are screened; JD experience stays with the parser."""
    _, jobs = _snapshot(store, run_id)
    rows = []
    for job in jobs:
        title = job["title"]
        title_scope, role = classify_title(title)
        if job["source_status"] != "OPEN":
            scope, reason = "closed", "Tracker reports the job closed"
        elif not job["source_verified"]:
            scope, reason = "source_unverified", "Company poll failed; prior source state carried forward"
        elif title_scope == "excluded_role":
            scope, reason = "excluded_role", "Title does not name one of the four target role families"
        elif title_scope == "excluded_senior":
            scope, reason = "excluded_senior", "Title names a senior role without an entry-level alternative"
        else:
            scope, reason = "target", "Target role title; degree and years remain for JD parser"
        rows.append({"job_id": job["job_id"], "scope": scope,
                     "role_family": role, "reason": reason})
    key = f"runs/{run_id}/title_screening.jsonl"
    _write_once(store, key, jsonl(rows))
    return {"run_id": run_id, "key": key, "job_count": len(rows),
            "scope_counts": dict(Counter(row["scope"] for row in rows))}


def check_jds(store: ObjectStore, run_id: str) -> dict:
    """Flag missing/suspicious source text without rewriting or semantically parsing it."""
    _, jobs = _snapshot(store, run_id)
    title_rows = read_jsonl(store.read_bytes(f"runs/{run_id}/title_screening.jsonl"))
    scope_by_id = {row["job_id"]: row for row in title_rows}
    if len(scope_by_id) != len(jobs) or {job["job_id"] for job in jobs} != set(scope_by_id):
        raise ValueError("Title screening does not cover the ingest snapshot exactly")
    rows = []
    for job in jobs:
        title_result = scope_by_id[job["job_id"]]
        source_text = job["description_text"]
        if title_result["scope"] != "target":
            jd_status, decision, reason = "not_checked", title_result["scope"], title_result["reason"]
        elif not source_text.strip():
            jd_status, decision, reason = "missing", "refetch", "Source description is empty"
        elif len(source_text.strip()) < MIN_JD_CHARS:
            jd_status, decision, reason = "suspect_short", "refetch", "Source description is unusually short"
        else:
            jd_status, decision, reason = "available", "parse", "Source text available; completeness is not guaranteed"
        rows.append({"job_id": job["job_id"], "role_family": title_result["role_family"],
                     "scope": title_result["scope"], "jd_status": jd_status,
                     "jd_chars": len(source_text.strip()), "jd_hash": job["content_hash"],
                     "decision": decision, "reason": reason})
    key = f"runs/{run_id}/screening.jsonl"
    _write_once(store, key, jsonl(rows))
    return {"run_id": run_id, "key": key, "job_count": len(rows),
            "decision_counts": dict(Counter(row["decision"] for row in rows))}


def finalize_preprocessing(store: ObjectStore, run_id: str) -> dict:
    """Write parser/refetch queues and advance only the prepared-snapshot pointer."""
    ingest, jobs = _snapshot(store, run_id)
    screening_key = f"runs/{run_id}/screening.jsonl"
    screening = read_jsonl(store.read_bytes(screening_key))
    decisions = {row["job_id"]: row for row in screening}
    if len(decisions) != len(jobs) or {job["job_id"] for job in jobs} != set(decisions):
        raise ValueError("Screening does not cover the ingest snapshot exactly")
    parse_queue, refetch_requests = [], []
    for job in jobs:
        decision = decisions[job["job_id"]]
        if decision["jd_hash"] != job["content_hash"]:
            raise ValueError(f"Stale JD screening for {job['job_id']}")
        if decision["decision"] == "parse":
            parse_queue.append({**job, "role_family": decision["role_family"]})
        elif decision["decision"] == "refetch":
            refetch_requests.append({
                "job_id": job["job_id"], "company": job["company"],
                "ats": job["source"]["ats"],
                "source_job_id": job["source"]["source_job_id"],
                "source_listing_id": job["source"].get("source_listing_id"),
                "official_url": job["source"]["url"],
                "jd_hash": job["content_hash"], "jd_status": decision["jd_status"],
                "reason": decision["reason"], "tracker_run_id": ingest["tracker_run_id"],
            })
    parse_key = f"runs/{run_id}/parse_queue.jsonl"
    refetch_key = f"runs/{run_id}/refetch_requests.jsonl"
    parse_data, refetch_data = jsonl(parse_queue), jsonl(refetch_requests)
    _write_once(store, parse_key, parse_data)
    _write_once(store, refetch_key, refetch_data)
    summary = {
        "run_id": run_id, "tracker_run_id": ingest["tracker_run_id"],
        "export_job_count": ingest["export_job_count"],
        "export_status_counts": ingest["export_status_counts"],
        "export_empty_description_count": ingest["export_empty_description_count"],
        "prepared_job_count": len(jobs),
        "skipped_failed_poll_rows": ingest["skipped_failed_poll_rows"],
        "change_counts": ingest["change_counts"],
        "decision_counts": dict(Counter(row["decision"] for row in screening)),
        "target_jd_status_counts": dict(Counter(row["jd_status"] for row in screening
                                                if row["scope"] == "target")),
        "target_role_counts": dict(Counter(row["role_family"] for row in screening
                                           if row["scope"] == "target")),
        "role_counts": dict(Counter(row["role_family"] for row in screening if row["decision"] == "parse")),
        "failed_companies": ingest["failed_companies"],
        "snapshot_key": ingest["snapshot_key"], "screening_key": screening_key,
        "parse_queue_key": parse_key, "refetch_requests_key": refetch_key,
        "artifact_sha256": {"parse_queue": sha256(parse_data), "refetch_requests": sha256(refetch_data)},
    }
    if sum(summary["decision_counts"].values()) != len(jobs):
        raise ValueError("Preprocessing accounting mismatch")
    summary_key = f"runs/{run_id}/summary.json"
    if store.exists(summary_key):
        if store.read_json(summary_key) != summary:
            raise ValueError("Immutable summary differs on retry")
    else:
        store.write_json(summary_key, summary)
    pointer = {"run_id": run_id, "tracker_run_id": ingest["tracker_run_id"],
               "snapshot_key": ingest["snapshot_key"], "summary_key": summary_key}
    if not store.exists("prepared/current.json") or store.read_json("prepared/current.json") != pointer:
        store.compare_and_swap_json("prepared/current.json", pointer,
                                    ingest["base_prepared_generation"])
    return summary
