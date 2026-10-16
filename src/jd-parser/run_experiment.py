"""Traceable, resumable JD-parsing experiment over one immutable job snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "schemas"), str(ROOT / "shared")]

from clause_router import route  # noqa: E402
from jd_parser import PARSER_VERSION, parse_job  # noqa: E402
from job_store import connect, import_snapshot, load_jobs, saved_parse, save_parse  # noqa: E402
from llm_client import call_json  # noqa: E402
from models import JDRequirements  # noqa: E402


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


class EventWriter:
    def __init__(self, path: Path, run_id: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = path.open("a", encoding="utf-8", buffering=1)
        self.run_id = run_id

    def emit(self, job, stage: str, status: str, **details) -> None:
        event = {
            "event_id": str(uuid.uuid4()), "run_id": self.run_id,
            "at": utc_now(), "job_id": job.job_id,
            "snapshot_id": job.snapshot_id, "content_hash": job.content_hash,
            "parser_version": PARSER_VERSION, "stage": stage, "status": status,
            "details": details,
        }
        self.stream.write(json.dumps(event, ensure_ascii=False) + "\n")
        self.stream.flush()

    def close(self) -> None:
        self.stream.close()


class TracedJDClient:
    def __init__(self, job, events: EventWriter):
        self.models = self
        self.job = job
        self.events = events

    def generate_content(self, *, model, contents, config):
        payload = json.loads(contents)
        clause_ids = [item["clause_id"] for item in payload["clauses"]]
        purpose = "qualification" if "path has quote" in config["system_instruction"] else "classification"
        messages = [
            {"role": "system", "content": config["system_instruction"]},
            {"role": "user", "content": contents},
        ]
        prompt_hash = hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()
        telemetry: dict = {}
        started = time.perf_counter()
        try:
            result = call_json(messages, model, telemetry=telemetry)
        except Exception as exc:
            self.events.emit(self.job, "llm", "failed", purpose=purpose,
                             clause_ids=clause_ids, prompt_sha256=prompt_hash,
                             model=model, elapsed_ms=round((time.perf_counter() - started) * 1000),
                             error_type=type(exc).__name__, error=str(exc)[:500], **telemetry)
            raise
        self.events.emit(
            self.job, "llm", "succeeded", purpose=purpose,
            clause_ids=clause_ids, prompt_sha256=prompt_hash,
            response_sha256=hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest(),
            model=model, elapsed_ms=round((time.perf_counter() - started) * 1000), **telemetry,
        )
        return SimpleNamespace(text=json.dumps(result, ensure_ascii=False))


def route_record(job) -> dict:
    routed = route(job.description_text)
    return {
        "job_id": job.job_id, "snapshot_id": job.snapshot_id,
        "content_hash": job.content_hash, "parser_version": PARSER_VERSION,
        "local": [requirement.model_dump() for requirement in routed.requirements],
        "model_bound": [
            {"clause_id": clause.id, "purpose": clause.purpose,
             "section": clause.section, "priority": clause.priority,
             "source_quote": clause.quote}
            for clause in routed.pending
        ],
        "ignored": [{"source_quote": quote, "reason": reason}
                    for quote, reason in routed.ignored],
    }


def run(input_path: Path, run_dir: Path, db_path: Path, model: str, *, limit: int | None = None) -> None:
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    jobs = load_jobs(input_path)
    selected = jobs[:limit] if limit else jobs
    input_sha256 = hashlib.sha256(input_path.read_bytes()).hexdigest()
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "manifest.json"
    manifest = {
        "run_id": run_dir.name, "input_path": str(input_path.resolve()),
        "input_sha256": input_sha256, "snapshot_id": selected[0].snapshot_id,
        "job_count": len(selected), "parser_version": PARSER_VERSION,
        "model": model, "evaluation_contract": "jd-eval-v1",
    }
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if any(old.get(key) != value for key, value in manifest.items()):
            raise ValueError("Run directory belongs to a different snapshot, model, or parser version")
    else:
        write_json(manifest_path, {**manifest, "started_at": utc_now()})

    events = EventWriter(run_dir / "events.jsonl", run_dir.name)
    db = connect(db_path)
    import_snapshot(db, input_path)
    results_dir = run_dir / "results"
    routing_dir = run_dir / "routing"
    successes = failures = 0
    try:
        for index, job in enumerate(selected, 1):
            key = hashlib.sha256(job.job_id.encode()).hexdigest()[:16]
            result_path = results_dir / f"{key}.json"
            events.emit(job, "job", "started", ordinal=index, total=len(selected))
            started = time.perf_counter()
            try:
                routing = route_record(job)
                write_json(routing_dir / f"{key}.json", routing)
                events.emit(job, "routing", "succeeded",
                            local_count=len(routing["local"]),
                            model_bound_count=len(routing["model_bound"]),
                            ignored_count=len(routing["ignored"]),
                            routing_artifact=str((routing_dir / f"{key}.json").relative_to(run_dir)))
                result = saved_parse(db, job, PARSER_VERSION, model)
                reused = result is not None
                if result is None:
                    result = parse_job(
                        job, TracedJDClient(job, events), model=model,
                        on_note=lambda note, **details: events.emit(
                            job, "parser_guard", "recorded", note=note, **details),
                    )
                    save_parse(db, job, result, model=model)
                if not isinstance(result, JDRequirements):
                    raise TypeError("Parser did not return JDRequirements")
                invalid_quotes = result.check_quotes(job.description_text)
                if invalid_quotes:
                    raise ValueError(f"Quotes absent from source JD: {invalid_quotes}")
                if len({r.id for r in result.requirements}) != len(result.requirements):
                    raise ValueError("Duplicate requirement IDs")
                write_json(result_path, result.model_dump())
                events.emit(job, "validation", "succeeded", requirement_count=len(result.requirements),
                            unresolved_count=sum(r.status == "unresolved" for r in result.requirements),
                            invalid_quote_count=0, reused=reused)
                events.emit(job, "job", "succeeded", ordinal=index, total=len(selected),
                            elapsed_ms=round((time.perf_counter() - started) * 1000),
                            result_artifact=str(result_path.relative_to(run_dir)))
                successes += 1
            except Exception as exc:
                failures += 1
                events.emit(job, "job", "failed", ordinal=index, total=len(selected),
                            elapsed_ms=round((time.perf_counter() - started) * 1000),
                            error_type=type(exc).__name__, error=str(exc)[:500])
                logging.exception("JD %s failed (%d/%d)", job.job_id, index, len(selected))
            if index % 10 == 0 or index == len(selected):
                logging.info("Progress %d/%d: %d succeeded, %d failed", index, len(selected), successes, failures)
    finally:
        db.close()
        events.close()

    from evaluate_jd_run import evaluate  # imported only after the run artifacts exist
    evaluate(input_path, run_dir)
    if failures:
        raise RuntimeError(f"Run finished with {failures} failed jobs; rerun the same command after diagnosis")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--db", type=Path, default=ROOT / "out" / "careergraph.sqlite")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if not args.model:
        parser.error("Set OPENAI_MODEL or pass --model")
    if not os.getenv("OPENAI_BASE_URL") and not os.getenv("OPENAI_API_KEY"):
        parser.error("Set OPENAI_BASE_URL or OPENAI_API_KEY")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.input, args.run_dir, args.db, args.model, limit=args.limit)


if __name__ == "__main__":
    main()
