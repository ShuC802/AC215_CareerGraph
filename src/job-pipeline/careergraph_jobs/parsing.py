"""Parse and audit each job independently, retaining all source evidence."""

from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from .contract import sha256
from .ingest import read_jsonl
from .storage import ObjectStore

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "schemas"), str(ROOT / "shared"), str(ROOT / "src" / "jd-parser")]

from jd_parser import PARSER_VERSION, parse_job  # noqa: E402
from parse_jobs import OpenAICompatibleJDClient  # noqa: E402
from run_experiment import route_record  # noqa: E402
from models import JDRequirements  # noqa: E402
from llm_client import call_json  # noqa: E402

AUDIT_VERSION = "ignored-clause-audit-v1"


def _cache_key(job: dict, model: str) -> str:
    version_key = sha256("|".join((job["content_hash"], PARSER_VERSION, model)))
    return f"derived/parses/{job['job_id']}/{version_key[:32]}.json"


def _validate(job: dict, result: JDRequirements) -> None:
    if result.job_id != job["job_id"] or result.snapshot_id != job["snapshot_id"]:
        raise ValueError("Parse identity does not match job snapshot")
    if result.parser_version != PARSER_VERSION or result.check_quotes(job["description_text"]):
        raise ValueError("Parser version or verbatim source quotes invalid")
    if len({r.id for r in result.requirements}) != len(result.requirements):
        raise ValueError("Duplicate requirement IDs")


def parse_legacy_run(store: ObjectStore, run_id: str, model: str, client=None) -> dict:
    ingest = store.read_json(f"runs/{run_id}/ingest.json")
    jobs = read_jsonl(store.read_bytes(ingest["snapshot_key"]))
    client = client or OpenAICompatibleJDClient()
    counts = Counter()
    for job in jobs:
        job_id = job["job_id"]
        result_key = f"runs/{run_id}/parses/{job_id}.json"
        trace_key = f"runs/{run_id}/routing/{job_id}.json"
        status_key = f"runs/{run_id}/parse_status/{job_id}.json"
        if store.exists(status_key) and store.read_json(status_key)["status"] in {"parsed", "missing_jd", "closed"}:
            counts[store.read_json(status_key)["status"]] += 1
            continue
        if job["source_status"] != "OPEN":
            status = "closed"
            payload = {"job_id": job_id, "status": status, "jd_hash": job["content_hash"]}
        elif not job["description_text"].strip():
            status = "missing_jd"
            payload = {"job_id": job_id, "status": status, "jd_hash": job["content_hash"]}
        else:
            try:
                route = route_record(SimpleNamespace(**job))
                if not store.exists(trace_key):
                    store.write_json(trace_key, route)
                cache_key = _cache_key(job, model)
                if store.exists(cache_key):
                    result = JDRequirements.model_validate(store.read_json(cache_key))
                    result.snapshot_id = job["snapshot_id"]
                    reused = True
                else:
                    result = parse_job(SimpleNamespace(**job), client, model=model)
                    _validate(job, result)
                    store.write_json(cache_key, result.model_dump())
                    reused = False
                _validate(job, result)
                if not store.exists(result_key):
                    store.write_json(result_key, result.model_dump())
                status = "parsed"
                payload = {"job_id": job_id, "status": status, "jd_hash": job["content_hash"],
                           "parser_version": PARSER_VERSION, "model": model, "reused": reused,
                           "requirement_count": len(result.requirements), "result_key": result_key,
                           "trace_key": trace_key}
            except Exception as exc:
                status = "parse_failed"
                payload = {"job_id": job_id, "status": status, "jd_hash": job["content_hash"],
                           "error_type": type(exc).__name__, "error": str(exc)[:500]}
        store.write_json(status_key, payload, create_only=not store.exists(status_key))
        counts[status] += 1
    summary = {"run_id": run_id, "model": model, "counts": dict(counts), "job_count": len(jobs)}
    store.write_json(f"runs/{run_id}/parse_summary.json", summary, create_only=False)
    return summary


def parse_run(store: ObjectStore, run_id: str | None, model: str, *, config=None, parse_run_id=None) -> dict:
    """MS4 entry point: only the finalized preprocessing queue is consumed."""
    from .parse_contract import ParseConfig
    from .prepared_parsing import parse_prepared_run

    config = config or ParseConfig(model=model, adapter=os.getenv("CAREERGRAPH_JD_ADAPTER", ""),
        adapter_version=os.getenv("CAREERGRAPH_JD_ADAPTER_VERSION", ""),
        classifier_url=os.getenv("CAREERGRAPH_CLASSIFIER_URL", ""),
        backup_url=os.getenv("CAREERGRAPH_CLASSIFIER_BACKUP_URL") or None)
    return parse_prepared_run(store, config, run_id=run_id, parse_run_id=parse_run_id)


AUDIT_INSTRUCTION = """For each original JD line, identify only explicit requirements imposed on an applicant.
You are checking lines an earlier parser ignored. Responsibilities, benefits, company description,
salary, recruiting process and universal employment policies are not applicant requirements.
Return JSON with exactly one key suspect_ids containing IDs of ignored lines that may be actual
applicant qualifications or skills. If uncertain, include the ID. Do not rewrite the text."""


def audit_ignored(ignored: list[dict], model: str) -> list[str]:
    candidates = [{"id": f"I{i}", "text": row["source_quote"], "reason": row["reason"]}
                  for i, row in enumerate(ignored) if row["reason"] not in {"heading"}]
    if not candidates:
        return []
    suspect = []
    by_id = {row["id"]: row["text"] for row in candidates}
    for start in range(0, len(candidates), 40):
        batch = candidates[start:start + 40]
        result = call_json([{"role": "system", "content": AUDIT_INSTRUCTION},
                            {"role": "user", "content": json.dumps({"ignored_lines": batch}, ensure_ascii=False)}], model)
        if not isinstance(result, dict) or set(result) != {"suspect_ids"} or not isinstance(result["suspect_ids"], list):
            raise ValueError("Invalid audit model response")
        known = {row["id"] for row in batch}
        ids = result["suspect_ids"]
        if any(not isinstance(item, str) or item not in known for item in ids):
            raise ValueError("Audit returned unknown line ID")
        suspect.extend(ids)
    return [by_id[item] for item in suspect]


def unaccounted_lines(description: str, trace: dict) -> list[str]:
    quotes = ([row["source_quote"] for row in trace["local"]] +
              [row["source_quote"] for row in trace["model_bound"]] +
              [row["source_quote"] for row in trace["ignored"]])
    missing = []
    for raw in description.splitlines():
        line = re.sub(r"^\s*(?:[-*•▪●◦·]|\d+[.)])\s+", "", raw.strip()).strip()
        if line and not any(line == quote or line in quote.splitlines() for quote in quotes):
            missing.append(raw)
    return missing


def audit_run(store: ObjectStore, run_id: str, model: str, *, client=None, auditor=None) -> dict:
    ingest = store.read_json(f"runs/{run_id}/ingest.json")
    jobs = read_jsonl(store.read_bytes(ingest["snapshot_key"]))
    client = client or OpenAICompatibleJDClient()
    auditor = auditor or audit_ignored
    counts = Counter()
    for job in jobs:
        job_id = job["job_id"]
        status_key = f"runs/{run_id}/audit_status/{job_id}.json"
        if store.exists(status_key) and store.read_json(status_key)["status"] in {"parsed_ready", "missing_jd", "closed"}:
            counts[store.read_json(status_key)["status"]] += 1
            continue
        parse_status = store.read_json(f"runs/{run_id}/parse_status/{job_id}.json")
        if parse_status["status"] != "parsed":
            payload = {"job_id": job_id, "status": parse_status["status"], "jd_hash": job["content_hash"]}
        else:
            try:
                audit_key = sha256("|".join((job["content_hash"], PARSER_VERSION, AUDIT_VERSION, model)))
                cache_key = f"derived/audits/{job_id}/{audit_key[:32]}.json"
                if store.exists(cache_key):
                    cached = store.read_json(cache_key)
                    result = JDRequirements.model_validate(cached["result"])
                    result.snapshot_id = job["snapshot_id"]
                    suspicious = cached["suspected_ignored_quotes"]
                    remaining = []
                    unaccounted = []
                    status = "parsed_ready"
                    reused = True
                else:
                    original = JDRequirements.model_validate(store.read_json(parse_status["result_key"]))
                    _validate(job, original)
                    trace = store.read_json(parse_status["trace_key"])
                    unaccounted = unaccounted_lines(job["description_text"], trace)
                    suspicious = auditor(trace["ignored"], model)
                    result = original
                    if suspicious:
                        result = parse_job(SimpleNamespace(**job), client, model=model,
                                           force_review_quotes=list(dict.fromkeys(suspicious)))
                        _validate(job, result)
                    remaining = [quote for quote in suspicious
                                 if not any(quote in req.source_quote for req in result.requirements)]
                    status = "audit_uncertain" if not result.requirements or remaining or unaccounted else "parsed_ready"
                    reused = False
                    if status == "parsed_ready":
                        store.write_json(cache_key, {"result": result.model_dump(),
                                                     "suspected_ignored_quotes": suspicious})
                _validate(job, result)
                output_key = f"runs/{run_id}/audited/{job_id}/{sha256(result.model_dump_json())[:24]}.json"
                if not store.exists(output_key):
                    store.write_json(output_key, result.model_dump())
                payload = {"job_id": job_id, "status": status, "jd_hash": job["content_hash"],
                           "suspected_ignored_quotes": suspicious, "remaining_suspects": remaining,
                           "unaccounted_lines": unaccounted, "reused": reused,
                           "result_key": output_key, "requirement_count": len(result.requirements)}
            except Exception as exc:
                payload = {"job_id": job_id, "status": "audit_uncertain", "jd_hash": job["content_hash"],
                           "error_type": type(exc).__name__, "error": str(exc)[:500]}
        store.write_json(status_key, payload, create_only=not store.exists(status_key))
        counts[payload["status"]] += 1
    summary = {"run_id": run_id, "model": model, "counts": dict(counts), "job_count": len(jobs)}
    store.write_json(f"runs/{run_id}/audit_summary.json", summary, create_only=False)
    return summary
