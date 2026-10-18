"""Evaluate JD experiment artifacts without claiming accuracy from partial labels."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "schemas"))
from models import JDRequirements  # noqa: E402


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int((len(ordered) - 1) * fraction))], 3)


def evaluate(input_path: Path, run_dir: Path) -> dict:
    jobs = json.loads(input_path.read_text(encoding="utf-8"))
    by_id = {job["job_id"]: job for job in jobs}
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if hashlib.sha256(input_path.read_bytes()).hexdigest() != manifest["input_sha256"]:
        raise ValueError("Input snapshot changed since this run began")
    selected = jobs[:manifest["job_count"]]
    results: dict[str, JDRequirements] = {}
    invalid: list[dict] = []
    for job in selected:
        key = hashlib.sha256(job["job_id"].encode()).hexdigest()[:16]
        path = run_dir / "results" / f"{key}.json"
        if not path.exists():
            continue
        try:
            result = JDRequirements.model_validate_json(path.read_text(encoding="utf-8"))
            if result.job_id != job["job_id"] or result.snapshot_id != job["snapshot_id"]:
                raise ValueError("Job identity mismatch")
            if result.parser_version != manifest["parser_version"]:
                raise ValueError("Parser version mismatch")
            bad_quotes = result.check_quotes(job["description_text"])
            if bad_quotes:
                raise ValueError(f"Non-verbatim quotes: {bad_quotes}")
            if len({req.id for req in result.requirements}) != len(result.requirements):
                raise ValueError("Duplicate requirement IDs")
            results[job["job_id"]] = result
        except Exception as exc:
            invalid.append({"job_id": job["job_id"], "error": str(exc)})

    events = read_jsonl(run_dir / "events.jsonl")
    model_events = [event for event in events if event["stage"] == "llm"]
    live = [event for event in model_events if event["status"] == "succeeded"
            and event["details"].get("cache_hit") is False]
    cached = [event for event in model_events if event["status"] == "succeeded"
              and event["details"].get("cache_hit") is True]
    durations = [event["details"]["request_seconds"] for event in live
                 if isinstance(event["details"].get("request_seconds"), (int, float))]
    last_job_event = {event["job_id"]: event for event in events if event["stage"] == "job"
                      and event["status"] in {"succeeded", "failed"}}
    job_seconds = [event["details"]["elapsed_ms"] / 1000 for event in last_job_event.values()
                   if isinstance(event["details"].get("elapsed_ms"), (int, float))]
    failure_errors = collections.Counter(event["details"].get("error_type", "unknown")
                                         for event in last_job_event.values() if event["status"] == "failed")
    last_routing_event = {event["job_id"]: event for event in events
                          if event["stage"] == "routing" and event["status"] == "succeeded"}
    guard_events = [event for event in events if event["stage"] == "parser_guard"]
    guard_counts = collections.Counter(event["details"].get("note", "unknown") for event in guard_events)
    routing_totals = collections.Counter()
    for event in last_routing_event.values():
        details = event["details"]
        routing_totals["local_requirements"] += details["local_count"]
        routing_totals["model_bound_clauses"] += details["model_bound_count"]
        routing_totals["ignored_lines"] += details["ignored_count"]
        routing_totals["jobs_with_no_model_bound_clauses"] += details["model_bound_count"] == 0
    calls_by_job: dict[str, list[dict]] = collections.defaultdict(list)
    guards_by_job: dict[str, list[dict]] = collections.defaultdict(list)
    for event in model_events:
        calls_by_job[event["job_id"]].append(event)
    for event in guard_events:
        guards_by_job[event["job_id"]].append(event)

    priority = collections.Counter()
    kind = collections.Counter()
    status = collections.Counter()
    family = collections.defaultdict(lambda: collections.Counter())
    level = collections.defaultdict(lambda: collections.Counter())
    review: list[dict] = []
    for event in guard_events:
        if event["details"].get("note") != "quote_restored_from_source":
            review.append({"job_id": event["job_id"], "reason": "parser_guard",
                           "detail": event["details"]})
    for job in selected:
        result = results.get(job["job_id"])
        if result is None:
            event = last_job_event.get(job["job_id"])
            review.append({"job_id": job["job_id"], "reason": "parse_missing_or_failed",
                           "detail": event["details"].get("error") if event else None})
            continue
        family[job["role_family"]]["jobs"] += 1
        level[job["level"]]["jobs"] += 1
        if not result.requirements:
            review.append({"job_id": job["job_id"], "reason": "zero_requirements"})
        if not any(req.priority == "eligibility" for req in result.requirements):
            review.append({"job_id": job["job_id"], "reason": "zero_eligibility_gates"})
        unresolved = [req for req in result.requirements if req.status == "unresolved"]
        if result.requirements and len(unresolved) / len(result.requirements) >= 0.5:
            review.append({"job_id": job["job_id"], "reason": "unresolved_majority",
                           "unresolved": len(unresolved), "requirements": len(result.requirements)})
        for req in result.requirements:
            priority[req.priority] += 1
            kind[req.kind] += 1
            status[req.status] += 1
            family[job["role_family"]]["requirements"] += 1
            family[job["role_family"]][req.status] += 1
            level[job["level"]]["requirements"] += 1
            level[job["level"]][req.status] += 1

    labels = ROOT / "data" / "labels" / "jd_requirements"
    anchors_total = anchors_found = priority_agree = kind_agree = 0
    label_jobs = label_jobs_with_outputs = anchors_on_completed_jobs = 0
    label_comparisons: list[dict] = []
    for label_path in sorted(labels.glob("*.json")):
        label = json.loads(label_path.read_text(encoding="utf-8"))
        if label["job_id"] not in {job["job_id"] for job in selected}:
            continue
        label_jobs += 1
        predicted = results.get(label["job_id"])
        if predicted:
            label_jobs_with_outputs += 1
            anchors_on_completed_jobs += len(label["requirements"])
        for item in label["requirements"]:
            anchors_total += 1
            matches = [req for req in predicted.requirements
                       if req.source_quote == item["source_quote"]] if predicted else []
            comparison = {
                "job_id": label["job_id"], "label_file": label_path.name,
                "source_quote": item["source_quote"],
                "label_priority": item["priority"], "label_kind": item["kind"],
                "predicted_priorities": sorted({req.priority for req in matches}),
                "predicted_kinds": sorted({req.kind for req in matches}),
                "quote_found": bool(matches),
            }
            label_comparisons.append(comparison)
            if matches:
                anchors_found += 1
                priority_match = any(req.priority == item["priority"] for req in matches)
                kind_match = any(req.kind == item["kind"] for req in matches)
                priority_agree += priority_match
                kind_agree += kind_match
                if not priority_match:
                    review.append({**comparison, "reason": "label_priority_disagreement"})
                if not kind_match:
                    review.append({**comparison, "reason": "label_kind_disagreement"})
            else:
                review.append({"job_id": label["job_id"], "reason": "label_quote_not_exactly_matched",
                               "label_file": label_path.name, "label_priority": item["priority"],
                               "source_quote": item["source_quote"]})

    summary = {
        "contract": "jd-eval-v1", "run_id": manifest["run_id"],
        "run_status": "complete" if len(results) == len(selected) and not invalid else "partial",
        "input_jobs": len(selected), "valid_outputs": len(results),
        "missing_outputs": len(selected) - len(results), "invalid_output_files": invalid,
        "requirements": sum(len(result.requirements) for result in results.values()),
        "priority_counts": dict(priority), "kind_counts": dict(kind), "status_counts": dict(status),
        "by_role_family": {key: dict(value) for key, value in family.items()},
        "by_level": {key: dict(value) for key, value in level.items()},
        "job_outcomes": dict(collections.Counter(event["status"] for event in last_job_event.values())),
        "job_elapsed_seconds": {
            "p50": percentile(job_seconds, 0.5), "p95": percentile(job_seconds, 0.95),
            "max": max(job_seconds, default=None),
        },
        "failure_error_types": dict(failure_errors),
        "routing_totals": dict(routing_totals),
        "parser_guard_counts": dict(guard_counts),
        "model_calls": {
            "succeeded": len(live) + len(cached), "failed": sum(event["status"] == "failed" for event in model_events),
            "live": len(live), "cached": len(cached),
            "classification": sum(event["details"].get("purpose") == "classification"
                                  for event in model_events if event["status"] == "succeeded"),
            "qualification": sum(event["details"].get("purpose") == "qualification"
                                 for event in model_events if event["status"] == "succeeded"),
            "live_prompt_tokens_known": sum(event["details"].get("prompt_tokens") or 0 for event in live),
            "live_completion_tokens_known": sum(event["details"].get("completion_tokens") or 0 for event in live),
            "live_request_seconds_p50": percentile(durations, 0.5),
            "live_request_seconds_p95": percentile(durations, 0.95),
            "live_request_seconds_max": max(durations, default=None),
        },
        "reference_label_diagnostics": {
            "label_jobs": label_jobs, "labeled_quote_anchors": anchors_total,
            "label_jobs_with_outputs": label_jobs_with_outputs,
            "anchors_on_completed_jobs": anchors_on_completed_jobs,
            "exact_quote_anchors_found": anchors_found,
            "priority_agreement_on_exact_quote": priority_agree,
            "kind_agreement_on_exact_quote": kind_agree,
            "meaning": "Five archived examples are reference anchors, not a certified exhaustive gold set. These are not precision, recall, or accuracy.",
        },
        "review_queue_rows": len(review),
        "review_queue_jobs": len({item["job_id"] for item in review}),
        "review_reason_counts": dict(collections.Counter(item["reason"] for item in review)),
        "accuracy": None,
        "accuracy_reason": "No verified exhaustive requirement-level gold labels for the 239-job run.",
    }
    write_json(run_dir / "evaluation.json", summary)
    trace_rows = []
    for job in selected:
        job_id = job["job_id"]
        result = results.get(job_id)
        outcome = last_job_event.get(job_id)
        routing = last_routing_event.get(job_id)
        calls = calls_by_job[job_id]
        trace_rows.append({
            "job_id": job_id, "snapshot_id": job["snapshot_id"],
            "content_hash": job["content_hash"], "parser_version": manifest["parser_version"],
            "role_family": job["role_family"], "level": job["level"],
            "status": "succeeded" if result else outcome["status"] if outcome else "not_started",
            "local_requirements": routing["details"]["local_count"] if routing else None,
            "model_bound_clauses": routing["details"]["model_bound_count"] if routing else None,
            "ignored_lines": routing["details"]["ignored_count"] if routing else None,
            "model_calls": len(calls),
            "model_cache_hits": sum(event["details"].get("cache_hit") is True for event in calls),
            "model_retries": sum(event["details"].get("retries") or 0 for event in calls),
            "model_request_seconds": round(sum(event["details"].get("request_seconds") or 0
                                               for event in calls), 3),
            "prompt_tokens_known": sum(event["details"].get("prompt_tokens") or 0 for event in calls),
            "completion_tokens_known": sum(event["details"].get("completion_tokens") or 0 for event in calls),
            "parser_guard_events": len(guards_by_job[job_id]),
            "requirements": len(result.requirements) if result else None,
            "unresolved": sum(req.status == "unresolved" for req in result.requirements) if result else None,
            "elapsed_ms": outcome["details"].get("elapsed_ms") if outcome else None,
            "error": outcome["details"].get("error") if outcome and outcome["status"] == "failed" else None,
        })
    (run_dir / "trace_summary.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in trace_rows), encoding="utf-8")
    (run_dir / "review_queue.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in review), encoding="utf-8")
    (run_dir / "reference_label_comparison.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in label_comparisons), encoding="utf-8")
    (run_dir / "parsed_results.jsonl").write_text(
        "".join(results[job["job_id"]].model_dump_json() + "\n"
                for job in selected if job["job_id"] in results), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.input, args.run_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
