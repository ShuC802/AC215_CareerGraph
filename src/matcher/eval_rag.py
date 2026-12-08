"""Paired context ablation on the 7 historical judge-gold pairs (54 labels).

Uses the original hand-labeled requirements, not current parser requirement IDs.
Run with the API environment (includes psycopg), an indexed RETRIEVAL_DATABASE_URL,
GCP_PROJECT_ID/ADC, and OPENAI_MODEL. Each new run uses a fresh output directory;
existing LLM response caching remains enabled and is reported explicitly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path

import match as M
from eval_judge import compare
from source_context import validate_source_context

sys.path.insert(0, str(M.REPO / "src/retrieval"))
import chunk_store  # noqa: E402
import retrieve  # noqa: E402

HERE = Path(__file__).resolve().parent
GOLD = HERE / "tests/judge_gold.json"
ARMS = ("baseline", "context")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def labeled_pairs(gold: dict) -> list[tuple[str, str]]:
    return sorted((resume, job) for resume, jobs in gold.items()
                  if not resume.startswith("_") and isinstance(jobs, dict) for job in jobs)


def aggregate(gold: dict, outputs: list[dict]) -> dict:
    expected = labeled_pairs(gold)
    keyed = {(row["resume"], row["job"]): row for row in outputs}
    if len(keyed) != len(outputs) or set(keyed) != set(expected):
        raise ValueError("Results must cover each labeled resume-job pair exactly once")
    counts = {arm: Counter() for arm in ARMS}
    unsupported_certainty = Counter()
    transitions, verdicts, paired = Counter(), Counter(), Counter()
    rows, actions, code_count = [], [], 0
    for resume, job in expected:
        item = keyed[resume, job]
        results = {arm: item[arm]["match"]["results"] for arm in ARMS}
        if [r["requirement_id"] for r in results["baseline"]] != [r["requirement_id"] for r in results["context"]]:
            raise ValueError(f"Requirement IDs/order differ: {resume}/{job}")
        code = {arm: [r for r in results[arm] if r["method"] != "llm"] for arm in ARMS}
        if code["baseline"] != code["context"]:
            raise ValueError(f"Code-routed results changed: {resume}/{job}")
        code_count += len(code["baseline"])
        by_id = {arm: {r["requirement_id"]: r for r in results[arm]} for arm in ARMS}
        if any(len(by_id[arm]) != len(results[arm]) for arm in ARMS):
            raise ValueError(f"Duplicate requirement IDs: {resume}/{job}")
        for rid, label in gold[resume][job].items():
            record = {"resume": resume, "job": job, "requirement_id": rid, **label}
            for arm in ARMS:
                result = by_id[arm].get(rid)
                if result is None or result["method"] != "llm":
                    raise ValueError(f"Missing or non-LLM gold judgment: {resume}/{job}/{rid}/{arm}")
                verdict = compare(result["status"], label["gold"], label["also_ok"])
                counts[arm][verdict] += 1
                if set([label["gold"]] + label["also_ok"]) == {"uncertain"} and result["status"] == "supported":
                    unsupported_certainty[arm] += 1
                record[arm] = {"verdict": verdict, **result}
            left, right = record["baseline"], record["context"]
            transitions[f"{left['status']} -> {right['status']}"] += 1
            verdicts[f"{left['verdict']} -> {right['verdict']}"] += 1
            acceptable = [record[arm]["verdict"] in ("strict", "lenient") for arm in ARMS]
            paired[{(False, True): "improved", (True, False): "worsened",
                    (True, True): "both_acceptable", (False, False): "both_unacceptable"}[tuple(acceptable)]] += 1
            rows.append(record)
        left, right = (item[arm]["match"]["recommendation"]["action"] for arm in ARMS)
        if left != right:
            actions.append({"resume": resume, "job": job, "baseline": left, "context": right})
    n = sum(len(gold[resume][job]) for resume, job in expected)
    metrics = {}
    for arm in ARMS:
        count = {key: counts[arm][key] for key in ("strict", "lenient", "overclaim", "underclaim", "other")}
        if sum(count.values()) != n or not n:
            raise ValueError("Missing scored judgments")
        metrics[arm] = {"n": n, "counts": count, "strict_accuracy": count["strict"] / n,
            "acceptable_accuracy": (count["strict"] + count["lenient"]) / n,
            "overclaim_rate": count["overclaim"] / n, "underclaim_rate": count["underclaim"] / n,
            "supported_when_only_uncertain_acceptable": unsupported_certainty[arm]}
    return {"pairs": len(expected), "labeled_judgments_per_arm": n, "metrics": metrics,
            "paired_acceptability": {key: paired[key] for key in
                ("improved", "worsened", "both_acceptable", "both_unacceptable")},
            "status_transitions": dict(transitions), "verdict_transitions": dict(verdicts),
            "identical_code_routed_results": code_count, "action_changes": actions, "judgments": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--as-of", type=date.fromisoformat, default=date(2026, 10, 15))
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    model, url = os.environ.get("OPENAI_MODEL"), os.environ.get("RETRIEVAL_DATABASE_URL")
    if not model or not url:
        parser.error("Set OPENAI_MODEL and RETRIEVAL_DATABASE_URL explicitly")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("--out must be new or empty; prior runs must remain inspectable")
    gold = json.loads(GOLD.read_text())
    pairs = labeled_pairs(gold)
    if len(pairs) != 7 or sum(len(gold[r][j]) for r, j in pairs) != 54:
        raise ValueError("Expected the reviewed historical benchmark: 7 pairs / 54 labels")
    jobs, _ = retrieve.load_catalog()
    by_job = {job["job_id"]: M.Job.model_validate(job) for job in jobs}
    profiles, jds, hashes = {}, {}, {str(GOLD.relative_to(M.REPO)): digest(GOLD)}
    for resume, job in pairs:
        profile_path = HERE / "tests/profiles" / f"{resume}.json"
        jd_path = M.REPO / "data/labels/jd_requirements" / f"{job}.json"
        profiles[resume] = M.ResumeProfile.model_validate_json(profile_path.read_text()).model_dump()
        jds[job] = json.loads(jd_path.read_text())
        jd = M.JDRequirements.model_validate(jds[job])
        source = by_job[jd.job_id]
        if jd.snapshot_id != source.snapshot_id or jd.check_quotes(source.description_text):
            raise ValueError(f"Historical JD does not match current source: {job}")
        labeled = gold[resume][job]
        reqs = {req["id"]: req for req in jds[job]["requirements"]}
        if len(reqs) != len(jds[job]["requirements"]) or any(
                rid not in reqs or M.route(reqs[rid]) != "llm" for rid in labeled):
            raise ValueError(f"Gold requirements are missing, duplicated, or no longer LLM-routed: {resume}/{job}")
        hashes[str(profile_path.relative_to(M.REPO))] = digest(profile_path)
        hashes[str(jd_path.relative_to(M.REPO))] = digest(jd_path)
    schedule = [{"resume": resume, "job": job, "job_id": jds[job]["job_id"],
                 "arms": list(ARMS if i % 2 == 0 else reversed(ARMS))}
                for i, (resume, job) in enumerate(pairs)]
    for relative in ("data/jobs/job.json", "data/processed/jd_requirements.jsonl", "data/aliases.json",
                     "src/matcher/match.py", "src/matcher/judge.py", "src/matcher/eval_rag.py",
                     "src/matcher/eval_judge.py", "shared/llm_client.py", "src/retrieval/retrieve.py",
                     "src/retrieval/chunk_store.py"):
        hashes[relative] = digest(M.REPO / relative)
    plan = {"benchmark": "historical-judge-gold-context-ablation-v1", "created_at": datetime.now(timezone.utc).isoformat(),
            "model": model, "base_url": os.environ.get("OPENAI_BASE_URL", ""), "as_of": args.as_of.isoformat(),
            "reasoning_effort": os.environ.get("LLM_REASONING_EFFORT", ""),
            "json_mode": os.environ.get("LLM_JSON_MODE", "0"), "temperature": 0,
            "max_tokens": os.environ.get("LLM_MAX_TOKENS", "8192"), "workers": args.workers,
            "cache_dir": str(M.llm_client.CACHE_DIR), "gold_reviewed_by": gold.get("reviewed_by"),
            "schedule": schedule, "sha256": hashes,
            "scope": "Original hand-labeled requirements; not current-parser accuracy or shortlist recall",
            "limits": ["54 correlated labels in 7 pairs, not 54 independent experiments",
                       "Agreement with first-pass historical labels, not definitive human-ground-truth accuracy",
                       "Acceptable alternatives are broad",
                       "compare() counts supported vs uncertain-only labels as other, not overclaim",
                       "Single model sample per arm; changes may include model variability",
                       "Status agreement does not establish semantic citation quality",
                       "Cache hits and uncached request costs are reported separately",
                       "Observed tokens exclude earlier empty responses and are not total billed cost",
                       "Cached answers may predate this run; provider model revision is not pinned"]}
    write(args.out / "plan.json", plan)
    contexts, embedding_calls = {}, []
    for resume in sorted(profiles):
        text = retrieve.resume_text(profiles[resume])
        vector, stats = retrieve.embed(text, "RETRIEVAL_QUERY", retrieve.project_id())
        selected = [jds[job] for r, job in pairs if r == resume]
        payload = chunk_store.retrieve(url, jobs, [jd["job_id"] for jd in selected], vector)
        contexts[resume] = validate_source_context(payload, by_job, selected)
        record = {"resume": resume, "model": retrieve.MODEL, "region": retrieve.REGION,
                  "dimensions": retrieve.DIMENSIONS, "query_sha256": retrieve.text_hash(text), **stats}
        embedding_calls.append(record)
        write(args.out / "contexts" / f"{resume}.json", {"embedding": record, "context": payload})
        print(f"Retrieved context for {resume}: {len(payload['chunks'])} chunks", flush=True)
    normalizer = M.Normalizer()

    def run(item):
        resume, job = item["resume"], item["job"]
        output = {**item}
        for arm in item["arms"]:
            calls = []

            def judge_call(messages, requested_model):
                telemetry = {}
                started = time.monotonic()
                try:
                    return M.llm_client.call_json(messages, requested_model, telemetry=telemetry)
                finally:
                    calls.append({"call_index": len(calls) + 1, "wall_seconds": round(time.monotonic() - started, 3),
                                  "prompt_sha256": hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest(),
                                  **telemetry})
                    write(args.out / "telemetry" / arm / resume / f"{job}.json", calls)

            started = time.monotonic()
            result, notes = M.match_one(profiles[resume], jds[job], normalizer=normalizer, as_of=args.as_of,
                judge_call=judge_call, model=model,
                source_context=contexts[resume][jds[job]["job_id"]] if arm == "context" else None)
            problems = M.validate_match(result, jds[job], profiles[resume])
            if problems or [r["requirement_id"] for r in result["results"]] != [r["id"] for r in jds[job]["requirements"]]:
                raise ValueError(f"Invalid {resume}/{job}/{arm}: {problems}")
            output[arm] = {"match": result, "notes": notes, "calls": calls,
                           "wall_seconds": round(time.monotonic() - started, 3)}
            write(args.out / arm / resume / f"{job}.json", result)
            write(args.out / "details" / resume / f"{job}.json", output)
            print(f"Completed {resume} / {job} / {arm}", flush=True)
        return output

    outputs = M.run_parallel(run, schedule, args.workers)
    report = {"plan": plan, "embedding_calls": embedding_calls,
              "context_artifacts": {resume: {"path": f"contexts/{resume}.json",
                  "sha256": digest(args.out / "contexts" / f"{resume}.json")} for resume in sorted(profiles)},
              **aggregate(gold, outputs), "pairs_detail": outputs}
    report["cost_telemetry"] = {}
    for arm in ARMS:
        calls = [call for output in outputs for call in output[arm]["calls"]]
        report["cost_telemetry"][arm] = {"judge_calls": len(calls),
            "cache_hits": sum(call.get("cache_hit") is True for call in calls),
            "uncached_calls": sum(call.get("cache_hit") is False for call in calls),
            "unknown_cache_status": sum("cache_hit" not in call for call in calls),
            "retries": sum(call.get("retries", 0) for call in calls),
            "pair_wall_seconds": sum(output[arm]["wall_seconds"] for output in outputs),
            "observed_prompt_tokens": sum(call.get("prompt_tokens") or 0 for call in calls),
            "observed_completion_tokens": sum(call.get("completion_tokens") or 0 for call in calls),
            "calls_with_token_usage": sum(call.get("prompt_tokens") is not None for call in calls)}
    write(args.out / "report.json", report)
    print(json.dumps({"report": str(args.out / "report.json"), "metrics": report["metrics"],
                      "paired_acceptability": report["paired_acceptability"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
