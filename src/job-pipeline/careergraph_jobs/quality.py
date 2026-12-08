"""Daily preprocessing quality checks against the last prepared run.

Nobody reviews each run by hand, so a run that looks like a source fault rather than a
change in the job market is marked degraded: its artifacts are written for inspection, but
``prepared/current.json`` keeps pointing at the previous good run and the task fails, which
makes the Vertex run visibly red. Set CAREERGRAPH_ACCEPT_DEGRADED to the run ID (or "1")
to accept a reviewed run.

Historical queue and failed-poll counts from 2026-11-06..27 do not trip the
corresponding checks: queue 329-367 jobs, failed company polls 124-141.
This is not a historical replay of lifecycle decisions or the closure-spike check.
"""

from __future__ import annotations

import os

QUEUE_DROP_SHARE = 0.5          # degraded if the parse queue falls below half of the last run
QUEUE_DROP_MIN_PREVIOUS = 20
FAILED_COMPANY_JUMP_MIN = 20    # degraded if failed polls grow by more than max(20, 25%)
FAILED_COMPANY_JUMP_SHARE = 0.25
CLOSURE_SPIKE_MIN = 25          # degraded if more than max(25, 25% of live jobs) close in one run
CLOSURE_SPIKE_SHARE = 0.25
CONFLICT_WARN = 10


class PreprocessingDegraded(RuntimeError):
    """The run's artifacts were written but not promoted to prepared/current.json."""


def evaluate(summary: dict, previous: dict | None) -> dict:
    lifecycle = summary["lifecycle"]
    queue = lifecycle["parse_queue_count"]
    failed = len(summary["failed_companies"])
    checks = []

    def check(name: str, level: str, message: str, **values) -> None:
        checks.append({"check": name, "level": level, "message": message, **values})

    if previous:
        prev_queue = previous.get("lifecycle", {}).get("parse_queue_count",
                                                       previous.get("decision_counts", {}).get("parse"))
        prev_failed = len(previous.get("failed_companies", []))
        prev_live = previous.get("lifecycle", {}).get("live_count") or prev_queue or 0
        if prev_queue and prev_queue >= QUEUE_DROP_MIN_PREVIOUS and queue < QUEUE_DROP_SHARE * prev_queue:
            check("parse_queue_drop", "degraded", "Parse queue fell below half of the last run",
                  current=queue, previous=prev_queue)
        if failed - prev_failed > max(FAILED_COMPANY_JUMP_MIN, FAILED_COMPANY_JUMP_SHARE * prev_failed):
            check("failed_company_jump", "degraded", "Many more company polls failed than in the last run",
                  current=failed, previous=prev_failed)
        if lifecycle["newly_closed"] > max(CLOSURE_SPIKE_MIN, CLOSURE_SPIKE_SHARE * prev_live):
            check("closure_spike", "degraded", "Unusually many target jobs closed in one run",
                  current=lifecycle["newly_closed"], previous_live=prev_live)
    else:
        check("no_previous_run", "warn", "First prepared run: nothing to compare against")
    if lifecycle["held_companies"]:
        check("mass_closure_held", "warn", "Closures held for companies that lost most jobs at once",
              companies=lifecycle["held_companies"])
    if lifecycle["newly_stale"]:
        check("jobs_became_stale", "warn", "Jobs had no confirming evidence for too long",
              count=lifecycle["newly_stale"])
    carried = lifecycle["text_source_counts"].get("carried_forward", 0)
    if carried:
        check("carried_forward_text", "warn", "Parsing uses the last good JD because today's fetch failed",
              count=carried)
    if lifecycle["conflicts"] > CONFLICT_WARN:
        check("source_conflicts", "warn", "Tracker says closed but the official posting is live",
              count=lifecycle["conflicts"])
    levels = {item["level"] for item in checks}
    status = "degraded" if "degraded" in levels else "warn" if "warn" in levels else "ok"
    return {"status": status, "checks": checks}


def accepted(run_id: str) -> bool:
    value = os.environ.get("CAREERGRAPH_ACCEPT_DEGRADED", "").strip()
    return value in {"1", "true", run_id}
