"""Regression check for the prepared JD parsing pipeline on the labeled corpus.

The production ``parse`` command runs unchanged; this script only builds its input
and scores its output against labels the project already has:

* level: 239 early-career jobs (all should stay recommendable) and 300 extra jobs
  whose early/other flag shows how many non-entry jobs the experience rule removes;
* selection: recall of the 36 human-reviewed test JDs (test_draft.csv label_human);
* extraction: coverage of the 5 hand-labeled three-array JDs (data/labels/jd_requirements).

It is a regression check, not an acceptance test: run it before and after a change
and compare. Use a separate store so the dev run never touches prepared/current.json.

    python scripts/parse_regression.py build  --store gs://BUCKET/careergraph-dev --run-id regress_v3
    python -m careergraph_jobs --store gs://BUCKET/careergraph-dev parse --run-id regress_v3 \
        --model MODEL --classifier-url URL --parse-run-id regress_v3_p1   # from src/job-pipeline
    python scripts/parse_regression.py report --store gs://BUCKET/careergraph-dev \
        --run-id regress_v3 --statuses-key parsing/regress_v3_p1/executions/<id>/statuses.json
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/job-pipeline"))
from careergraph_jobs.contract import careergraph_level, sha256  # noqa: E402
from careergraph_jobs.ingest import jsonl, read_jsonl  # noqa: E402
from careergraph_jobs.storage import ObjectStore  # noqa: E402

LABELS = ROOT / "data/labels"
SNAPSHOT = "snap_regression"


def corpus():
    """(job, label) pairs: 239 with their exact source text, 300 rebuilt from lines."""
    db = sqlite3.connect(ROOT / "data/processed/careergraph.sqlite")
    lines = defaultdict(list)
    meta = {}
    for name, group in [("lines.jsonl", "core239"), ("extra_lines.jsonl", "extra300")]:
        for raw in (LABELS / "lines" / name).open(encoding="utf-8"):
            row = json.loads(raw)
            lines[row["job_id"]].append(row)
            meta[row["job_id"]] = {"group": group, "split": row["split"], "label_level": row["level"],
                                   "title": row["title"], "company": row["company"]}
    texts = {job_id: json.loads(raw)["description_text"]
             for job_id, raw in db.execute("select job_id, raw_json from jobs")}
    for job_id, info in sorted(meta.items()):
        text = texts.get(job_id)
        if text is None:  # extra jobs: the exported lines are the source text
            text = "\n".join(r["text"] for r in sorted(lines[job_id], key=lambda r: r["line_no"]))
        safe = "reg_" + sha256(job_id)[:20]
        job = {"job_id": safe, "snapshot_id": SNAPSHOT, "title": info["title"], "company": info["company"],
               "description_text": text, "content_hash": "sha256:" + sha256(text),
               "source": {"ats": "html", "source_job_id": job_id, "url": ""}}
        expected = None if info["group"] == "extra300" and info["label_level"] == "other" else True
        yield job, {**info, "label_job_id": job_id, "job_id": safe, "expected_eligible": expected,
                    "title_decides": careergraph_level(info["title"]) is not None}


def build(store: ObjectStore, run_id: str):
    jobs, labels = zip(*corpus())
    data = jsonl(list(jobs))
    store.write_bytes(f"runs/{run_id}/parse_queue.jsonl", data)
    store.write_bytes(f"runs/{run_id}/regression_labels.jsonl", jsonl(list(labels)))
    store.write_json(f"runs/{run_id}/summary.json", {
        "run_id": run_id, "parse_queue_key": f"runs/{run_id}/parse_queue.jsonl",
        "artifact_sha256": {"parse_queue": sha256(data)}, "decision_counts": {"parse": len(jobs)},
        "note": "regression corpus; not a preprocessing run"})
    return {"run_id": run_id, "jobs": len(jobs), "groups": dict(Counter(lab["group"] for lab in labels))}


def _overlap(a: str, b: str) -> bool:
    norm = lambda s: re.sub(r"\W+", " ", s).strip().lower()  # noqa: E731
    a, b = norm(a), norm(b)
    return bool(a and b) and (a in b or b in a)


def report(store: ObjectStore, run_id: str, statuses_key: str):
    labels = {row["job_id"]: row for row in read_jsonl(store.read_bytes(f"runs/{run_id}/regression_labels.jsonl"))}
    statuses = store.read_json(statuses_key)
    out = {"jobs": len(statuses), "status": dict(Counter(s["status"] for s in statuses)),
           "review": dict(Counter(r for s in statuses for r in s.get("review_reasons", []))),
           "rejected_part_codes": dict(sum((Counter(s.get("rejected_part_codes", {})) for s in statuses), Counter())),
           "needs_review_rows": sum(s.get("needs_review_rows", 0) for s in statuses),
           "records": sum(s.get("record_count", 0) for s in statuses)}
    level = defaultdict(Counter)
    wrongly_excluded, other_kept = [], []
    by_label = {}
    for status in statuses:
        lab = labels[status["job_id"]]
        by_label[lab["label_job_id"]] = status
        if "level_key" not in status:
            level[lab["group"]]["no_result"] += 1
            continue
        value = store.read_json(status["level_key"])
        bucket = f"{lab['group']}:{lab['label_level']}:{'title' if lab['title_decides'] else 'rule'}"
        level[bucket]["eligible" if value["recommendation_eligible"] else "excluded"] += 1
        level[bucket]["uncertain"] += value["reason"] == "experience_uncertain"
        if lab["expected_eligible"] and not value["recommendation_eligible"]:
            wrongly_excluded.append({"label_job_id": lab["label_job_id"], "title": lab["title"],
                                     "min_years": value["required_min_years"], "evidence": value["evidence_ids"]})
        if lab["expected_eligible"] is None and value["recommendation_eligible"] and not lab["title_decides"]:
            other_kept.append({"label_job_id": lab["label_job_id"], "title": lab["title"], "reason": value["reason"]})
    out["level"] = {k: dict(v) for k, v in sorted(level.items())}
    out["level_wrongly_excluded"] = wrongly_excluded
    out["level_other_still_eligible"] = {"count": len(other_kept), "sample": other_kept[:25]}

    # Selection recall on the human-reviewed test JDs.
    gold = defaultdict(dict)
    with (LABELS / "lines/test_draft.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            gold[row["job_id"]][int(row["line_no"])] = (row["label_human"] == "1", row["text"])
    tp = fn = fp = checked = mismatched = 0
    missed = []
    for label_job_id, lines in gold.items():
        status = by_label.get(label_job_id)
        key = (status or {}).get("attempt_key", "") + "/selection.json"
        if not status or status["status"] != "parsed" or not store.exists(key):
            continue
        selected = {row["line_no"]: row for row in store.read_json(key)["lines"]}
        checked += 1
        for line_no, (keep, text) in lines.items():
            row = selected.get(line_no)
            if row is None or row["text"].strip() != text.strip():
                mismatched += 1
                continue
            tp += keep and row["selected"]
            fn += keep and not row["selected"]
            fp += row["selected"] and not keep
            if keep and not row["selected"]:
                missed.append({"label_job_id": label_job_id, "line_no": line_no, "text": text[:160]})
    out["selection_test36"] = {"jobs_checked": checked, "line_mismatches": mismatched,
                               "recall": round(tp / (tp + fn), 4) if tp + fn else None,
                               "precision": round(tp / (tp + fp), 4) if tp + fp else None, "missed": missed}

    # Extraction coverage on the 5 hand-labeled three-array JDs.
    extraction = []
    for path in sorted((LABELS / "jd_requirements").glob("*.json")):
        hand = json.loads(path.read_text(encoding="utf-8"))
        status = by_label.get(hand["job_id"])
        if not status or "result_key" not in status:
            extraction.append({"label": path.stem, "result": "missing"})
            continue
        parsed = store.read_json(status["result_key"])
        quotes = [r["source_quote"] for r in parsed["candidate_requirements"]]
        gold_quotes = [r["source_quote"] for r in hand["requirements"]]
        missing = [q for q in gold_quotes if not any(_overlap(q, p) for p in quotes)]
        extra = [q for q in quotes if not any(_overlap(q, g) for g in gold_quotes)]
        extraction.append({"label": path.stem, "gold": len(gold_quotes), "parsed": len(quotes),
                           "covered": len(gold_quotes) - len(missing), "missing": missing, "not_in_gold": extra})
    out["extraction_hand5"] = extraction
    return out


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("command", choices=["build", "report"])
    cli.add_argument("--store", required=True)
    cli.add_argument("--run-id", required=True)
    cli.add_argument("--statuses-key")
    args = cli.parse_args()
    store = ObjectStore(args.store)
    if args.command == "build":
        result = build(store, args.run_id)
    else:
        if not args.statuses_key:
            cli.error("report needs --statuses-key from the parse summary")
        result = report(store, args.run_id, args.statuses_key)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
