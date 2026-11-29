"""Cheap, source-grounded screening before JD requirement parsing."""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timezone

from . import lifecycle, quality
from .contract import sha256
from .ingest import jsonl, read_jsonl
from .storage import ObjectStore
from .text_clean import html_to_text, looks_like_html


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
    """Gate target JDs on official ATS field collection, not Tracker text length."""
    _, jobs = _snapshot(store, run_id)
    title_rows = read_jsonl(store.read_bytes(f"runs/{run_id}/title_screening.jsonl"))
    scope_by_id = {row["job_id"]: row for row in title_rows}
    if len(scope_by_id) != len(jobs) or {job["job_id"] for job in jobs} != set(scope_by_id):
        raise ValueError("Title screening does not cover the ingest snapshot exactly")
    source_summary = store.read_json(f"runs/{run_id}/source_enrichment.json")
    checked_rows = read_jsonl(store.read_bytes(source_summary["source_checked_key"]))
    unresolved_rows = read_jsonl(store.read_bytes(source_summary["source_unresolved_key"]))
    checked_by_id = {row["job_id"]: row for row in checked_rows}
    unresolved_by_id = {row["job_id"]: row for row in unresolved_rows}
    _, previous_ledger, _ = lifecycle.previous_run(store, run_id)
    candidates, _ = lifecycle.source_candidates(jobs, title_rows, previous_ledger)
    if (len(checked_by_id) != len(checked_rows) or len(unresolved_by_id) != len(unresolved_rows)
            or set(checked_by_id) & set(unresolved_by_id)
            or set(checked_by_id) | set(unresolved_by_id) != set(candidates)):
        raise ValueError("Source check does not cover candidate jobs exactly")
    raw_by_id = candidates
    for job_id, row in checked_by_id.items():
        if (row["tracker_content_hash"] != raw_by_id[job_id]["content_hash"]
                or row["content_hash"] != "sha256:" + sha256(row["description_text"])):
            raise ValueError(f"Source JD hash mismatch for {job_id}")
    rows = []
    for job in jobs:
        title_result = scope_by_id[job["job_id"]]
        if title_result["scope"] != "target":
            decision, reason = title_result["scope"], title_result["reason"]
            checked = checked_by_id.get(job["job_id"])
            jd_status = ("source_checked" if checked else
                         "source_unresolved" if job["job_id"] in unresolved_by_id else "not_checked")
            jd_chars = len(checked["description_text"]) if checked else len(job["description_text"].strip())
            jd_hash = checked["content_hash"] if checked else job["content_hash"]
        elif job["job_id"] in checked_by_id:
            source = checked_by_id[job["job_id"]]
            jd_status, decision = "source_checked", "parse"
            reason = "Official ATS fields collected; page completeness is not guaranteed"
            jd_chars, jd_hash = len(source["description_text"]), source["content_hash"]
        else:
            source = unresolved_by_id[job["job_id"]]
            jd_status, decision, reason = "source_unresolved", "refetch", source["reason"]
            jd_chars, jd_hash = len(job["description_text"].strip()), job["content_hash"]
        rows.append({"job_id": job["job_id"], "role_family": title_result["role_family"],
                     "scope": title_result["scope"], "jd_status": jd_status,
                     "jd_chars": jd_chars, "jd_hash": jd_hash,
                     "decision": decision, "reason": reason})
    key = f"runs/{run_id}/screening.jsonl"
    _write_once(store, key, jsonl(rows))
    return {"run_id": run_id, "key": key, "job_count": len(rows),
            "decision_counts": dict(Counter(row["decision"] for row in rows))}


def _as_of(source: dict, checked_rows: list[dict]) -> datetime:
    """The run's own check time, so a retried run makes identical decisions."""
    stamp = source.get("checked_at") or max(
        (row["source_checked_at"] for row in checked_rows if row.get("check_kind") == "fetched"),
        default=None)
    if stamp is None:
        return datetime.now(timezone.utc)
    return datetime.fromisoformat(stamp.replace("Z", "+00:00"))


def finalize_preprocessing(store: ObjectStore, run_id: str) -> dict:
    """Update the job lifecycle ledger, write parser/refetch queues and a quality report,
    and advance the prepared-snapshot pointer only when the run is not degraded."""
    ingest, jobs = _snapshot(store, run_id)
    source = store.read_json(f"runs/{run_id}/source_enrichment.json")
    checked_rows = read_jsonl(store.read_bytes(source["source_checked_key"]))
    checked_by_id = {row["job_id"]: row for row in checked_rows}
    unresolved_by_id = {row["job_id"]: row for row in
                        read_jsonl(store.read_bytes(source["source_unresolved_key"]))}
    screening_key = f"runs/{run_id}/screening.jsonl"
    screening = read_jsonl(store.read_bytes(screening_key))
    decisions = {row["job_id"]: row for row in screening}
    if len(decisions) != len(jobs) or {job["job_id"] for job in jobs} != set(decisions):
        raise ValueError("Screening does not cover the ingest snapshot exactly")
    refetch_requests = []
    for job in jobs:
        decision = decisions[job["job_id"]]
        checked = checked_by_id.get(job["job_id"])
        expected_hash = checked["content_hash"] if checked else job["content_hash"]
        if decision["jd_hash"] != expected_hash:
            raise ValueError(f"Stale JD screening for {job['job_id']}")
        if decision["decision"] == "parse" and checked is None:
            raise ValueError(f"Missing official source text for {job['job_id']}")
        if decision["decision"] == "refetch":
            refetch_requests.append({
                "job_id": job["job_id"], "company": job["company"],
                "ats": job["source"]["ats"],
                "source_job_id": job["source"]["source_job_id"],
                "source_listing_id": job["source"].get("source_listing_id"),
                "official_url": job["source"]["url"],
                "jd_hash": job["content_hash"], "jd_status": decision["jd_status"],
                "reason": decision["reason"], "tracker_run_id": ingest["tracker_run_id"],
            })

    # Lifecycle: every target-title job that is open now or was tracked before.
    as_of = _as_of(source, checked_rows)
    pointer, previous_ledger, previous_summary = lifecycle.previous_run(store, run_id)
    role_of = {job_id: classify_title(row["job"]["title"])[1] for job_id, row in previous_ledger.items()}
    target_ids = set()
    for job in jobs:
        scope, role = classify_title(job["title"])
        if scope == "target":
            role_of[job["job_id"]] = role
            if job["source_status"] == "OPEN" or job["job_id"] in previous_ledger:
                target_ids.add(job["job_id"])
    ledger, held = lifecycle.update(previous_ledger, jobs, target_ids, role_of, checked_by_id,
                                    unresolved_by_id, set(ingest["failed_companies"]), as_of)
    parse_queue = []
    for row in ledger:
        row["title_scope"] = classify_title(row["job"]["title"])[0]
        if row["title_scope"] != "target":
            row["queue"], row["text_source"] = "hold", None
        if row["queue"] != "parse":
            continue
        job = row["job"]
        text = checked_by_id.get(row["job_id"]) or row["last_good"]
        description, content_hash = text["description_text"], text["content_hash"]
        if looks_like_html(description):
            # Carried-forward text saved before escaped-HTML cleaning; never queue markup.
            description = html_to_text(description)
            content_hash = "sha256:" + sha256(description)
        parse_queue.append({**job, "role_family": row["role_family"],
                            "tracker_content_hash": job["content_hash"],
                            "description_text": description,
                            "content_hash": content_hash,
                            "source_fields": text["source_fields"],
                            "source_checked_at": text["source_checked_at"],
                            "source_verification": ("carried_forward" if row["text_source"] == "carried_forward"
                                                    else text["verification"]),
                            "lifecycle_status": row["status"]})

    parse_key = f"runs/{run_id}/parse_queue.jsonl"
    refetch_key = f"runs/{run_id}/refetch_requests.jsonl"
    ledger_key = f"runs/{run_id}/job_ledger.jsonl"
    parse_data, refetch_data, ledger_data = jsonl(parse_queue), jsonl(refetch_requests), jsonl(ledger)
    _write_once(store, parse_key, parse_data)
    _write_once(store, refetch_key, refetch_data)
    _write_once(store, ledger_key, ledger_data)
    summary = {
        "run_id": run_id, "tracker_run_id": ingest["tracker_run_id"],
        "as_of": as_of.isoformat(),
        "previous_run_id": pointer["run_id"] if pointer else None,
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
        "role_counts": dict(Counter(row["role_family"] for row in parse_queue)),
        "failed_companies": ingest["failed_companies"],
        "source_checked_count": source["source_checked_count"],
        "source_fetched_count": source["source_fetched_count"],
        "source_reused_count": source["source_reused_count"],
        "source_unresolved_count": source["unresolved_count"],
        "source_unresolved_by_reason": source["unresolved_by_reason"],
        "source_checked_key": source["source_checked_key"],
        "source_unresolved_key": source["source_unresolved_key"],
        "lifecycle": {**lifecycle.counts(ledger), "held_companies": held,
                      "parse_queue_count": len(parse_queue),
                      "ledger_version": lifecycle.LEDGER_VERSION},
        "snapshot_key": ingest["snapshot_key"], "screening_key": screening_key,
        "parse_queue_key": parse_key, "refetch_requests_key": refetch_key, "ledger_key": ledger_key,
        "artifact_sha256": {"parse_queue": sha256(parse_data), "refetch_requests": sha256(refetch_data),
                            "job_ledger": sha256(ledger_data)},
    }
    if sum(summary["decision_counts"].values()) != len(jobs):
        raise ValueError("Preprocessing accounting mismatch")
    summary["quality"] = quality.evaluate(summary, previous_summary)
    summary_key = f"runs/{run_id}/summary.json"
    if store.exists(summary_key):
        if store.read_json(summary_key) != summary:
            raise ValueError("Immutable summary differs on retry")
    else:
        store.write_json(summary_key, summary)
    if summary["quality"]["status"] == "degraded" and not quality.accepted(run_id):
        failing = "; ".join(item["message"] for item in summary["quality"]["checks"]
                            if item["level"] == "degraded")
        raise quality.PreprocessingDegraded(
            f"{run_id} is degraded and was not promoted ({failing}). Review {summary_key}; "
            f"set CAREERGRAPH_ACCEPT_DEGRADED={run_id} to accept it.")
    new_pointer = {"run_id": run_id, "tracker_run_id": ingest["tracker_run_id"],
                   "snapshot_key": ingest["snapshot_key"],
                   "source_checked_key": source["source_checked_key"], "summary_key": summary_key,
                   "ledger_key": ledger_key}
    if not store.exists("prepared/current.json") or store.read_json("prepared/current.json") != new_pointer:
        store.compare_and_swap_json("prepared/current.json", new_pointer,
                                    ingest["base_prepared_generation"])
    return summary
