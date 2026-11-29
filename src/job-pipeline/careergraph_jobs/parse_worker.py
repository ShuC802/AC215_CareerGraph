"""One killable worker producing a standalone, grounded three-array JD."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

from google.api_core.exceptions import PreconditionFailed

from .classifier import ClassifierClient
from .contract import sha256
from .parse_contract import NO_CLASSIFIER, ParseConfig, cache_key, validate_result
from .parse_level import infer_level
from .parse_storage import ParseStore, optional_json, put_once

from candidate_selection import SkillVocabulary, select_lines
from classified_parser import ClassifiedJD, parse_selected
from models import JDRequirements
from union_parser import parse_union
from llm_client import _vertex_token, parse_json


def record_format(record) -> str:
    return record.get("format", "classified")


def rebound(job, record):
    """Re-validate a stored parse for the current queue job and snapshot."""
    if record.get("job_id") != job["job_id"] or record.get("content_hash") != job["content_hash"]:
        raise ValueError("Cached parse source identity mismatch")
    identity = record["identity"]
    if record_format(record) == "jd_requirements":
        result = JDRequirements.model_validate(record["result"])
        if result.parser_version != identity["parser_version"] or result.job_id != job["job_id"]:
            raise ValueError("Cached payload versions differ from its cache identity")
        if result.check_quotes(job["description_text"]):
            raise ValueError("Cached parse has ungrounded evidence")
        result.snapshot_id = job["snapshot_id"]
        return validate_result(job, result.model_dump())
    classified = ClassifiedJD.model_validate(record["classified"])
    if (classified.parser_version != identity["parser_version"]
            or classified.classifier_model != record["classifier_model"]
            or classified.selection_version != identity["selection_version"]
            or classified.threshold != identity["threshold"]
            or classified.aliases_sha256 != identity["aliases_sha256"]):
        raise ValueError("Cached payload versions differ from its cache identity")
    if classified.source_sha256 != sha256(job["description_text"]) or classified.job_id != job["job_id"]:
        raise ValueError("Cached classified output belongs to another JD")
    for group in [classified.candidate_requirements, classified.job_conditions, classified.technical_context]:
        if any(row.source_quote not in job["description_text"] for row in group):
            raise ValueError("Cached classified output has ungrounded evidence")
    classified.snapshot_id = job["snapshot_id"]
    return validate_result(job, classified.model_dump())


def read_cache(store, key, job, identity, model):
    record = optional_json(store, key)
    if record is None:
        return None
    if (record.get("schema_version") != 2 or record.get("identity") != identity
            or record.get("classifier_model") != model):
        raise ValueError("Cached parse version mismatch")
    rebound(job, record)
    return record


def carry_forward(store, job, output_format=None):
    """Choose the newest validated prior result for exactly the same original JD.

    With ``output_format`` only results downstream can read are eligible: a
    JDRequirements run never recovers a three-array parse, and vice versa.
    """
    records = []
    prefix = f"derived/jd_parses/v2/{sha256(job['job_id'])[:16]}"
    for key in store.list_keys(prefix):
        if not key.endswith(".json"):
            continue
        try:
            record = store.read_json(key)
        except ValueError:
            continue
        if not isinstance(record, dict) or record.get("schema_version") != 2 or not isinstance(record.get("identity"), dict):
            continue
        if record.get("content_hash") != job["content_hash"]:
            continue
        if output_format is not None and record_format(record) != output_format:
            continue
        try:
            rebound(job, record)
        except (ValueError, KeyError, TypeError):
            continue
        records.append((record.get("created_at", ""), key, record))
    return max(records, key=lambda item: (item[0], item[1]))[1:] if records else None


class Attempt:
    def __init__(self, store, prefix):
        self.store, self.prefix, self.stage = store, prefix, "starting"
        self.sequence = self.llm_calls = self.checkpoints = 0

    def event(self, stage):
        self.stage = stage
        self.sequence += 1
        put_once(self.store, f"{self.prefix}/events/{self.sequence:04}.json",
                 {"stage": stage, "llm_calls": self.llm_calls})

    def save(self, name, value):
        put_once(self.store, f"{self.prefix}/{name}.json", value)
        return f"{self.prefix}/{name}.json"

    def checkpoint(self, value):
        self.checkpoints += 1
        self.save(f"checkpoints/{self.checkpoints:04}", value)


class BoundedLLM:
    def __init__(self, config, attempt, deadline):
        self.config, self.attempt, self.deadline = config, attempt, deadline
        self.models = self

    def generate_content(self, *, model, contents, config):
        from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

        kwargs = {"response_format": {"type": "json_object"}} if os.getenv("LLM_JSON_MODE", "0") == "1" else {}
        if os.getenv("LLM_REASONING_EFFORT"):
            kwargs["reasoning_effort"] = os.environ["LLM_REASONING_EFFORT"]
        for index in range(self.config.max_attempts):
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Per-job deadline exhausted before LLM request")
            self.attempt.llm_calls += 1
            number = self.attempt.llm_calls
            self.attempt.event("llm")
            api_key = _vertex_token() if "aiplatform.googleapis.com" in os.getenv("OPENAI_BASE_URL", "") else os.getenv("OPENAI_API_KEY", "")
            messages = [{"role": "system", "content": config["system_instruction"]},
                        {"role": "user", "content": contents}]
            self.attempt.save(f"llm/{number:04}_request", {"model": model, "messages": messages})
            try:
                with OpenAI(api_key=api_key, max_retries=0,
                            timeout=min(remaining, self.config.llm_timeout)) as client:
                    response = client.chat.completions.create(model=model, messages=messages, temperature=0,
                        max_tokens=int(os.getenv("LLM_MAX_TOKENS", "8192")), **kwargs)
                text = response.choices[0].message.content or ""
                self.attempt.save(f"llm/{number:04}_response",
                                  {"text": text, "finish_reason": response.choices[0].finish_reason})
                if response.choices[0].finish_reason == "length":
                    raise ValueError("LLM response reached its token limit")
                try:
                    text = json.dumps(parse_json(text))
                except ValueError:
                    pass  # parse_selected owns the shared maximum of two format repairs.
                return SimpleNamespace(text=text)
            except (APIConnectionError, APITimeoutError, APIStatusError) as exc:
                self.attempt.save(f"llm/{number:04}_error",
                                  {"error_type": type(exc).__name__, "status_code": getattr(exc, "status_code", None)})
                status = getattr(exc, "status_code", None)
                retryable = status is None or status == 429 or status >= 500
                if not retryable or index + 1 == self.config.max_attempts:
                    raise
                wait = 2 ** index
                if time.monotonic() + wait >= self.deadline:
                    raise TimeoutError("Per-job deadline exhausted during LLM backoff") from exc
                time.sleep(wait)


def review(result) -> dict:
    """Per-job review signals: nothing the parser could not ground is hidden as success."""
    if isinstance(result, JDRequirements):
        rows, primary, rejected = result.requirements, result.requirements, []
    else:
        rows = result.candidate_requirements + result.job_conditions + result.technical_context
        primary, rejected = result.candidate_requirements, result.rejected_parts
    reasons = []
    if not primary:
        reasons.append("empty_candidate_requirements")
    if rejected:
        reasons.append("rejected_parts")
    if any(row.status != "resolved" for row in rows):
        reasons.append("needs_review_rows")
    codes = {}
    for part in rejected:
        codes[part["code"]] = codes.get(part["code"], 0) + 1
    return {"review_reasons": reasons, "rejected_part_codes": codes,
            "needs_review_rows": sum(row.status != "resolved" for row in rows), "record_count": len(rows)}


def _result_name(result) -> str:
    return "result" if isinstance(result, JDRequirements) else "classified"


def materialize(attempt, job, record, *, status, key):
    result = rebound(job, record)
    result_key = attempt.save(_result_name(result), result.model_dump())
    level_key = attempt.save("level", infer_level(job["title"], result))
    attempt.save("provenance", {"origin_attempt_key": record.get("origin_attempt_key"),
                               "score_cache_key": record.get("score_cache_key"),
                               "selection_key": record.get("selection_key")})
    return {"status": status, "cache_key": key, "result_key": result_key, "level_key": level_key,
            "format": record_format(record), "classifier_model": record["classifier_model"],
            "result_identity": record["identity"], **review(result)}


def _parse_fresh(job, config, attempt, deadline, scored, identity):
    """Run the configured parser; returns (result, format, selection trace)."""
    llm = BoundedLLM(config, attempt, deadline)
    source = SimpleNamespace(**job)
    if config.parser == "classified":
        vocabulary = SkillVocabulary(Path(config.aliases))
        if vocabulary.sha256 != identity["aliases_sha256"]:
            raise ValueError("Alias file changed during this parsing run")
        selected = select_lines(job["description_text"], scored.predictions,
                                threshold=config.threshold, vocabulary=vocabulary)
        attempt.save("selection", selected.to_dict())
        attempt.event("parser")
        result = parse_selected(source, selected, llm, model=config.model, vocabulary=vocabulary,
                                on_progress=attempt.checkpoint)
        return result, "classified"
    attempt.event("parser")
    result, trace = parse_union(source, llm, model=config.model,
                                predictions=None if scored is None else scored.predictions,
                                threshold=config.threshold, rescue_reasons=config.rescue_reasons)
    attempt.save("selection", {"parser": config.parser, "threshold": config.threshold,
                               "rescue_reasons": list(config.rescue_reasons), "lines": trace})
    return result, "jd_requirements"


def process_job(store, job, config, identity, models, attempt):
    deadline = time.monotonic() + config.job_timeout
    attempt.event("cache")
    primary = models.get(config.classifier_url.rstrip("/"))
    initial_models = [primary] if primary else list(models.values())
    for model in dict.fromkeys(initial_models):
        key = cache_key(job, identity, model)
        record = read_cache(store, key, job, identity, model)
        if record is not None:
            return materialize(attempt, job, record, status="reused", key=key)
    scored, model = None, NO_CLASSIFIER
    if config.uses_classifier:
        attempt.event("classifier")
        client = ClassifierClient(store, config.classifier_url, backup_url=config.backup_url,
                                  timeout=config.classifier_timeout, max_attempts=config.max_attempts)
        scored = client.classify(job["description_text"], expected_models=models)
        attempt.save("classifier", {"model": scored.model, "cache_key": scored.cache_key,
                                    "cache_hit": scored.cache_hit, "failures": scored.failures,
                                    "http_attempts": scored.http_attempts})
        model = scored.model
        # Backup parses are reused only after the primary has actually failed.
        cached = read_cache(store, cache_key(job, identity, model), job, identity, model)
        if cached is not None:
            return materialize(attempt, job, cached, status="reused", key=cache_key(job, identity, model))
    attempt.event("selection")
    result, output_format = _parse_fresh(job, config, attempt, deadline, scored, identity)
    attempt.save(_result_name(result), result.model_dump())
    attempt.event("validation")
    validate_result(job, result.model_dump())
    record = {"schema_version": 2, "format": output_format, "job_id": job["job_id"],
              "content_hash": job["content_hash"], "identity": identity, "classifier_model": model,
              ("classified" if output_format == "classified" else "result"): result.model_dump(),
              "created_at": datetime.now(timezone.utc).isoformat()}
    record.update(origin_attempt_key=attempt.prefix,
                  score_cache_key=None if scored is None else scored.cache_key,
                  selection_key=attempt.prefix + "/selection.json")
    attempt.event("storage")
    key = cache_key(job, identity, model)
    # A winner may have a different timestamp; its validated payload is authoritative.
    try:
        store.write_json(key, record)
    except (FileExistsError, PreconditionFailed):
        record = read_cache(store, key, job, identity, model)
    rebound(job, record)
    return {"status": "parsed", "cache_key": key,
            "result_key": f"{attempt.prefix}/{_result_name(result)}.json",
            "level_key": attempt.save("level", infer_level(job["title"], result)),
            "format": output_format, "classifier_model": model, "result_identity": identity,
            **review(result)}


def worker_entry(root, job, settings, identity, models, prefix, pipe):
    attempt = Attempt(ParseStore(root), prefix)
    try:
        config = ParseConfig(**settings)
        output = process_job(attempt.store, job, config, identity, models, attempt)
    except Exception as exc:
        output = {"status": "failed", "stage": attempt.stage, "error_type": type(exc).__name__,
                  "error": str(exc)[:1000]}
    output["llm_calls"] = attempt.llm_calls
    try:
        pipe.send(output)
    finally:
        pipe.close()
