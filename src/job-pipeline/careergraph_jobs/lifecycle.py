"""Per-job lifecycle across preprocessing runs.

A failed fetch is never evidence that a job closed. Each run combines two sources:

* Tracker status, which counts only when that company's poll succeeded; and
* CareerGraph's own official-ATS check (``refresh_source_jds``).

Rules, in order:

1. The official posting is live              -> active (wins over a Tracker CLOSED; recorded as a conflict).
2. Both sources say closed                   -> closed at once.
3. One source says closed                    -> suspect_closed; closed after CLOSE_AFTER_NEGATIVE_RUNS
                                                consecutive runs. Held instead when one company loses
                                                most of its jobs in a single run (mass closure).
4. Tracker says open                         -> active.
5. No usable evidence (every source failed)  -> status unchanged; stale once nothing has confirmed
                                                the job open for MAX_UNVERIFIED_DAYS. Stale is not
                                                closed: the job recovers as soon as evidence returns.

Active and suspect jobs are parsed with fresh official text, or with the last successfully
fetched text while it is at most MAX_UNVERIFIED_DAYS old. The ledger is written per run and
read back through ``prepared/current.json``, so a failed run never advances it.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta

from .ingest import read_jsonl
from .storage import ObjectStore

LEDGER_VERSION = "job-lifecycle-v1"
CLOSE_AFTER_NEGATIVE_RUNS = 2
MAX_UNVERIFIED_DAYS = 7
FORGET_AFTER_DAYS = 30
MASS_CLOSURE_MIN_JOBS = 5
MASS_CLOSURE_SHARE = 0.5

ACTIVE, SUSPECT, CLOSED, STALE = "active", "suspect_closed", "closed", "stale"
LIVE = {ACTIVE, SUSPECT}

# How each refresh_source_jds outcome counts as evidence about the posting.
ATS_EVIDENCE_BY_REASON = {
    "posting_not_current": "closed",          # the official board answered without this posting
    "source_request_failed": "unknown",       # the request failed: says nothing
    "source_jd_missing_or_short": "open_no_text",
    "unsupported_provider": "none",
    "missing_registry_source": "none",
    "missing_listing_path": "none",
}


def _time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def tracker_evidence(job: dict | None, failed_companies: set[str], company: str) -> str:
    """'open', 'closed' or 'unknown'. A row missing from a successful poll counts as closed."""
    if company in failed_companies:
        return "unknown"
    if job is None:
        return "closed"
    if not job.get("source_verified", True):
        return "unknown"
    return "open" if job["source_status"] == "OPEN" else "closed"


def ats_evidence(job_id: str, checked: dict[str, dict], unresolved: dict[str, dict]) -> str:
    """'open', 'cached', 'closed', 'unknown', 'open_no_text', 'none' or 'not_checked'."""
    if job_id in checked:
        return "open" if checked[job_id].get("check_kind") == "fetched" else "cached"
    if job_id in unresolved:
        return ATS_EVIDENCE_BY_REASON.get(unresolved[job_id]["reason"], "none")
    return "not_checked"


def decide(prior: dict | None, tracker: str, ats: str, now: datetime, *, hold_closure: bool = False) -> dict:
    """Return status, reason, negative_runs, last_open_at and conflict for one job."""
    prior_status = prior["status"] if prior else None
    negative_runs = prior["negative_runs"] if prior and prior_status != ACTIVE else 0
    last_open_at = prior["last_open_at"] if prior else None
    stamp = now.isoformat()
    conflict = False
    if ats in {"open", "open_no_text"}:
        status, reason, negative_runs, last_open_at = ACTIVE, "official_posting_live", 0, stamp
        conflict = tracker == "closed"
    elif tracker == "closed" and ats == "closed":
        status, reason = CLOSED, "both_sources_closed"
        negative_runs = max(negative_runs + 1, CLOSE_AFTER_NEGATIVE_RUNS)
    elif "closed" in (tracker, ats):
        reason = "official_posting_gone" if ats == "closed" else "tracker_closed"
        if prior is None:
            status, reason, negative_runs = CLOSED, "closed_when_first_seen", CLOSE_AFTER_NEGATIVE_RUNS
        elif prior_status == CLOSED:
            status, negative_runs = CLOSED, negative_runs + 1
        elif hold_closure:
            status, reason = prior_status or ACTIVE, "mass_closure_held"
        else:
            negative_runs += 1
            status = CLOSED if negative_runs >= CLOSE_AFTER_NEGATIVE_RUNS else SUSPECT
    elif tracker == "open":
        status, reason, negative_runs, last_open_at = ACTIVE, "tracker_open", 0, stamp
    else:
        negative_runs = 0  # Unknown evidence interrupts consecutive closure confirmations.
        status, reason = prior_status or ACTIVE, "no_evidence"
        if status in LIVE | {STALE} and (
                last_open_at is None or now - _time(last_open_at) > timedelta(days=MAX_UNVERIFIED_DAYS)):
            status = STALE
    if last_open_at is None and status in LIVE:
        last_open_at = stamp
    return {"status": status, "reason": reason, "negative_runs": negative_runs,
            "last_open_at": last_open_at, "conflict": conflict}


def bootstrap(previous_checked: list[dict], previous_jobs: list[dict]) -> dict[str, dict]:
    """Seed a ledger from the last prepared run's source-checked JDs (pre-ledger runs)."""
    jobs = {job["job_id"]: job for job in previous_jobs}
    return {row["job_id"]: {"job_id": row["job_id"], "company": jobs[row["job_id"]]["company"],
                            "title": jobs[row["job_id"]]["title"], "job": jobs[row["job_id"]],
                            "status": ACTIVE, "negative_runs": 0,
                            "last_open_at": row["source_checked_at"], "status_since": row["source_checked_at"],
                            "last_good": row} for row in previous_checked}


def previous_run(store: ObjectStore, run_id: str) -> tuple[dict | None, dict[str, dict], dict | None]:
    """Load the same prepared baseline for source checks, finalization and retries."""
    pinned = f"runs/{run_id}/previous_prepared.json"
    if store.exists(pinned):
        pointer = store.read_json(pinned)["pointer"]
    else:
        pointer = store.read_json("prepared/current.json") if store.exists("prepared/current.json") else None
        if pointer and pointer.get("run_id") == run_id:
            raise ValueError("Prepared pointer already names this run but its previous run was not pinned")
        store.write_json(pinned, {"pointer": pointer})
    if pointer is None:
        return None, {}, None
    summary = store.read_json(pointer["summary_key"]) if pointer.get("summary_key") else None
    if pointer.get("ledger_key"):
        ledger = {row["job_id"]: row for row in read_jsonl(store.read_bytes(pointer["ledger_key"]))}
    elif pointer.get("source_checked_key"):
        ledger = bootstrap(read_jsonl(store.read_bytes(pointer["source_checked_key"])),
                           read_jsonl(store.read_bytes(pointer["snapshot_key"])))
    else:
        ledger = {}
    return pointer, ledger, summary


def source_candidates(jobs: list[dict], screening: list[dict],
                      previous: dict[str, dict]) -> tuple[dict[str, dict], set[str]]:
    """Check current targets plus previously live jobs now closed or missing.

    Closure checks use a fresh request, since cached text cannot confirm a posting
    is still live. Missing jobs retain their last complete source locator.
    """
    by_id = {job["job_id"]: job for job in jobs}
    candidates = {row["job_id"]: by_id[row["job_id"]] for row in screening if row["scope"] == "target"}
    force_fetch = set()
    for job_id, prior in previous.items():
        job = by_id.get(job_id)
        if prior["status"] in LIVE and (job is None or job["source_status"] != "OPEN"):
            candidates[job_id] = job if job is not None else prior["job"]
            force_fetch.add(job_id)
    return candidates, force_fetch


def update(previous: dict[str, dict], jobs: list[dict], target_ids: set[str], role_of: dict[str, str | None],
           checked: dict[str, dict], unresolved: dict[str, dict], failed_companies: set[str],
           now: datetime) -> tuple[list[dict], list[str]]:
    """Return (ledger rows sorted by job_id, companies whose closures were held)."""
    by_id = {job["job_id"]: job for job in jobs}
    # Closed and stale jobs are remembered for FORGET_AFTER_DAYS so a reopening is recognised.
    tracked = target_ids | {job_id for job_id, row in previous.items()
                            if row["status"] in LIVE
                            or now - _time(row["status_since"]) <= timedelta(days=FORGET_AFTER_DAYS)}
    evidence = {}
    for job_id in tracked:
        job, prior = by_id.get(job_id), previous.get(job_id)
        company = job["company"] if job else prior["company"]
        evidence[job_id] = (company, tracker_evidence(job, failed_companies, company),
                            ats_evidence(job_id, checked, unresolved))

    # One company losing most of its live jobs in one run is a source fault, not a hiring freeze.
    live_by_company, negative_by_company = Counter(), Counter()
    for job_id, (company, tracker, ats) in evidence.items():
        prior = previous.get(job_id)
        if prior and prior["status"] in LIVE:
            live_by_company[company] += 1
            if "closed" in (tracker, ats) and ats not in {"open", "open_no_text"} \
                    and not (tracker == "closed" and ats == "closed"):
                negative_by_company[company] += 1
    held = sorted(company for company, count in negative_by_company.items()
                  if count >= MASS_CLOSURE_MIN_JOBS and count / live_by_company[company] >= MASS_CLOSURE_SHARE)

    rows = []
    for job_id in sorted(tracked):
        company, tracker, ats = evidence[job_id]
        prior, job = previous.get(job_id), by_id.get(job_id)
        result = decide(prior, tracker, ats, now, hold_closure=company in held)
        status_since = (prior["status_since"] if prior and prior["status"] == result["status"]
                        else now.isoformat())
        last_good = checked.get(job_id) or (prior or {}).get("last_good")
        text_source = None
        if result["status"] in LIVE:
            if job_id in checked:
                text_source = "fresh" if checked[job_id].get("check_kind") == "fetched" else "cached"
            elif last_good and now - _time(last_good["source_checked_at"]) <= timedelta(days=MAX_UNVERIFIED_DAYS):
                text_source = "carried_forward"
        rows.append({
            "job_id": job_id, "company": company,
            "job": job if job is not None else prior["job"],
            "title": job["title"] if job else (prior or {}).get("title"),
            "role_family": role_of.get(job_id) or (prior or {}).get("role_family"),
            **result, "status_since": status_since,
            "previous_status": prior["status"] if prior else None,
            "tracker_evidence": tracker, "ats_evidence": ats,
            "text_source": text_source, "queue": "parse" if text_source else "hold",
            "last_good": last_good, "ledger_version": LEDGER_VERSION,
        })
    return rows, held


def counts(rows: list[dict]) -> dict:
    """Summary numbers for the run summary and the quality gate."""
    transitions = Counter(row["status"] for row in rows if row["status"] != row["previous_status"])
    return {
        "status_counts": dict(Counter(row["status"] for row in rows)),
        "reason_counts": dict(Counter(row["reason"] for row in rows)),
        "text_source_counts": dict(Counter(row["text_source"] or "none" for row in rows)),
        "newly_closed": transitions.get(CLOSED, 0),
        "newly_stale": transitions.get(STALE, 0),
        "newly_suspect": transitions.get(SUSPECT, 0),
        "reopened": sum(row["previous_status"] in {CLOSED, STALE} and row["status"] in LIVE for row in rows),
        "conflicts": sum(row["conflict"] for row in rows),
        "live_count": sum(row["status"] in LIVE for row in rows),
    }
