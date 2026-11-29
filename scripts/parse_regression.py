"""Measure JD parsing against the labels the project already has.

One scorer, three inputs, so MS2, the union parser and MS4 are compared on equal terms
(see src/job-pipeline/EVALUATION.md):

* ``baseline``  offline, no LLM: MS2's historical parses of the 239 JDs
  (data/processed/jd_requirements.jsonl) plus the current rules' line selection.
* ``admission`` offline, no LLM: rules x classifier admission table on the 36
  human-reviewed test JDs, from the training run's predictions.jsonl.
* ``build`` / ``report``: the real harness on the 539 labeled JDs. Build a queue in
  a separate dev store, run ``careergraph_jobs parse --parser {ms2,union,classified}``,
  then score its statuses.

Labels: core239 jobs are all early career (should stay eligible); extra300 jobs carry
an early/other flag; test_draft.csv label_human marks requirement lines on the 36
test JDs; data/labels/jd_requirements holds 5 hand-labeled JDs.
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
from careergraph_jobs import parse_contract  # noqa: E402,F401 - puts jd-parser and schemas on sys.path
from careergraph_jobs.contract import careergraph_level, sha256  # noqa: E402
from careergraph_jobs.ingest import jsonl, read_jsonl  # noqa: E402
from careergraph_jobs.parse_level import infer_level  # noqa: E402
from careergraph_jobs.storage import ObjectStore  # noqa: E402

LABELS = ROOT / "data/labels"
SNAPSHOT = "snap_regression"
THRESHOLDS = (0.01, 0.05, 0.1, 0.3, 0.5)


# ---------------------------------------------------------------- labels ---
def label_meta() -> dict:
    meta, lines = {}, defaultdict(list)
    for name, group in [("lines.jsonl", "core239"), ("extra_lines.jsonl", "extra300")]:
        for raw in (LABELS / "lines" / name).open(encoding="utf-8"):
            row = json.loads(raw)
            lines[row["job_id"]].append(row)
            meta[row["job_id"]] = {"group": group, "split": row["split"], "label_level": row["level"],
                                   "title": row["title"], "company": row["company"]}
    for job_id, info in meta.items():
        info["expected_eligible"] = None if info["group"] == "extra300" and info["label_level"] == "other" else True
        info["title_decides"] = careergraph_level(info["title"]) is not None
        info["lines"] = sorted(lines[job_id], key=lambda r: r["line_no"])
    return meta


def source_texts() -> dict:
    db = sqlite3.connect(ROOT / "data/processed/careergraph.sqlite")
    return {job_id: json.loads(raw)["description_text"] for job_id, raw in db.execute("select job_id, raw_json from jobs")}


def human_lines() -> dict:
    gold = defaultdict(dict)
    with (LABELS / "lines/test_draft.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            gold[row["job_id"]][int(row["line_no"])] = (row["label_human"] == "1", row["text"].strip())
    return gold


def hand_labeled() -> dict:
    out = {}
    for path in sorted((LABELS / "jd_requirements").glob("*.json")):
        hand = json.loads(path.read_text(encoding="utf-8"))
        out[hand["job_id"]] = {"label": path.stem, "quotes": [r["source_quote"] for r in hand["requirements"]]}
    return out


# ---------------------------------------------------------------- scoring ---
def score_level(levels: dict, meta: dict) -> dict:
    """levels: label job id -> infer_level output (missing = no result)."""
    table, wrongly_excluded, other_kept = defaultdict(Counter), [], []
    for job_id, info in meta.items():
        bucket = f"{info['group']}:{info['label_level']}:{'title' if info['title_decides'] else 'rule'}"
        value = levels.get(job_id)
        if value is None:
            table[bucket]["no_result"] += 1
            continue
        table[bucket]["eligible" if value["recommendation_eligible"] else "excluded"] += 1
        table[bucket]["uncertain"] += value["reason"] == "experience_uncertain"
        if info["expected_eligible"] and not value["recommendation_eligible"]:
            wrongly_excluded.append({"job_id": job_id, "title": info["title"], "min_years": value["required_min_years"]})
        if info["expected_eligible"] is None and value["recommendation_eligible"] and not info["title_decides"]:
            other_kept.append({"job_id": job_id, "title": info["title"], "reason": value["reason"]})
    rule_jobs = [j for j, i in meta.items() if i["expected_eligible"] and not i["title_decides"] and j in levels]
    return {"by_group": {k: dict(v) for k, v in sorted(table.items())},
            "early_wrongly_excluded": {"count": len(wrongly_excluded), "of_rule_decided": len(rule_jobs),
                                       "jobs": wrongly_excluded},
            "other_still_eligible": {"count": len(other_kept), "sample": other_kept[:25]}}


def score_selection(selected: dict, gold: dict) -> dict:
    """selected: label job id -> {line_no: bool}. Recall/precision on human-marked lines."""
    tp = fn = fp = jobs = 0
    missed = []
    for job_id, lines in gold.items():
        if job_id not in selected:
            continue
        jobs += 1
        for line_no, (keep, text) in lines.items():
            chosen = selected[job_id].get(line_no, False)
            tp += keep and chosen
            fn += keep and not chosen
            fp += chosen and not keep
            if keep and not chosen:
                missed.append({"job_id": job_id, "line_no": line_no, "text": text[:160]})
    return {"jobs": jobs, "gold_lines": tp + fn, "selected_lines": tp + fp, "found": tp, "missed": fn,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None,
            "precision": round(tp / (tp + fp), 4) if tp + fp else None, "missed_lines": missed}


def _norm(value: str) -> str:
    return re.sub(r"\W+", " ", value).strip().lower()


def _overlap(a: str, b: str) -> bool:
    a, b = _norm(a), _norm(b)
    return bool(a and b) and (a in b or b in a)


def score_extraction(quotes: dict, hand: dict) -> list[dict]:
    """quotes: label job id -> parsed requirement quotes; coverage of the 5 hand-labeled JDs."""
    out = []
    for job_id, gold in hand.items():
        parsed = quotes.get(job_id)
        if parsed is None:
            out.append({"label": gold["label"], "result": "missing"})
            continue
        missing = [q for q in gold["quotes"] if not any(_overlap(q, p) for p in parsed)]
        extra = [q for q in parsed if not any(_overlap(q, g) for g in gold["quotes"])]
        out.append({"label": gold["label"], "gold": len(gold["quotes"]), "parsed": len(parsed),
                    "covered": len(gold["quotes"]) - len(missing), "missing": missing, "not_in_gold": extra})
    return out


def _summary(extraction: list[dict]) -> dict:
    rows = [r for r in extraction if "gold" in r]
    gold, covered = sum(r["gold"] for r in rows), sum(r["covered"] for r in rows)
    return {"jobs": len(rows), "gold": gold, "covered": covered,
            "coverage": round(covered / gold, 4) if gold else None,
            "parsed": sum(r["parsed"] for r in rows), "not_in_gold": sum(len(r["not_in_gold"]) for r in rows)}


def _requirement_quotes(result: dict) -> list[str]:
    rows = result["requirements"] if "requirements" in result else result["candidate_requirements"]
    return [r["source_quote"] for r in rows]


# ------------------------------------------------------------- commands ---
def baseline() -> dict:
    """MS2 as shipped: historical parses + current rules' line selection. No LLM calls."""
    from clause_router import route
    from models import JDRequirements
    meta, texts = label_meta(), source_texts()
    parses = {}
    for raw in (ROOT / "data/processed/jd_requirements.jsonl").open(encoding="utf-8"):
        row = json.loads(raw)
        parses[row["job_id"]] = JDRequirements.model_validate(row)
    core = {j: i for j, i in meta.items() if i["group"] == "core239"}
    levels = {j: infer_level(core[j]["title"], parses[j]) for j in core if j in parses}
    selected = {j: {n: d[0] == "kept" for n, d in route(texts[j]).decisions.items()} for j in core if j in texts}
    extraction = score_extraction({j: [r.source_quote for r in p.requirements] for j, p in parses.items()},
                                  hand_labeled())
    return {"what": "MS2 historical parses (data/processed/jd_requirements.jsonl) + current rules' selection",
            "parser_versions": dict(Counter(p.parser_version for p in parses.values())),
            "selection_test36": score_selection(selected, human_lines()),
            "extraction_hand5": {"summary": _summary(extraction), "jobs": extraction},
            "level_core239": score_level(levels, core),
            "note": "extra300 level needs parses; run the harness with --parser ms2 for it"}


def admission(predictions_path: Path, rescue_reasons: tuple[str, ...]) -> dict:
    """Rules x classifier on the 36 human-reviewed test JDs; no LLM calls."""
    from candidate_selection import SkillVocabulary, select_lines
    from clause_router import route
    meta, texts, gold = label_meta(), source_texts(), human_lines()
    scores = defaultdict(dict)
    model = None
    for raw in predictions_path.open(encoding="utf-8"):
        row = json.loads(raw)
        job_id, _, line = row["line_id"].rpartition("#L")
        scores[job_id][int(line)] = float(row["score"])
        model = row.get("model", model)
    vocabulary = SkillVocabulary()
    variants = defaultdict(dict)
    cells = defaultdict(Counter)
    reasons = defaultdict(Counter)
    skipped = []
    for job_id in gold:
        text = texts.get(job_id)
        if text is None or job_id not in scores:
            skipped.append(job_id)
            continue
        decisions = route(text).decisions
        lines = {n: raw.strip() for n, raw in enumerate(text.splitlines(), 1) if n in decisions}
        if set(lines) - set(scores[job_id]):
            skipped.append(job_id)
            continue
        job_scores = scores[job_id]
        prediction = {"model": model or "predictions", "lines": [
            {"line_no": n, "text": next(r["text"] for r in meta[job_id]["lines"] if r["line_no"] == n),
             "score": job_scores[n]} for n in sorted(lines)]}
        variants["ms2_rules"][job_id] = {n: decisions[n][0] == "kept" for n in lines}
        ms4 = select_lines(text, prediction, threshold=0.01, vocabulary=vocabulary)
        variants["ms4_classifier_plus_rescue@0.01"][job_id] = {row.line_no: row.selected for row in ms4.lines}
        for t in THRESHOLDS:
            variants[f"classifier_only@{t}"][job_id] = {n: job_scores[n] >= t for n in lines}
            variants[f"union@{t}"][job_id] = {
                n: decisions[n][0] == "kept" or (decisions[n][1] in rescue_reasons and job_scores[n] >= t)
                for n in lines}
        for n in lines:
            keep = gold[job_id].get(n, (False, ""))[0]
            kept, reason = decisions[n][0] == "kept", decisions[n][1]
            for t in THRESHOLDS:
                high = job_scores[n] >= t
                cell = ("both" if kept and high else "rules_only" if kept else "classifier_only" if high else "neither")
                cells[t][cell + ":lines"] += 1
                cells[t][cell + ":gold"] += keep
                if not kept:
                    reasons[f"{reason}@{t}"]["lines"] += 1
                    reasons[f"{reason}@{t}"]["gold"] += keep
                    reasons[f"{reason}@{t}"]["classifier_high"] += high
                    reasons[f"{reason}@{t}"]["gold_and_high"] += keep and high
    results = {name: {k: v for k, v in score_selection(sel, gold).items() if k != "missed_lines"}
               for name, sel in sorted(variants.items())}
    return {"what": "line admission on the 36 human-reviewed test JDs", "classifier_model": model,
            "rescue_reasons": list(rescue_reasons), "skipped_jobs": skipped, "variants": results,
            "cells_by_threshold": {str(t): dict(c) for t, c in cells.items()},
            "ignored_by_reason": {k: dict(v) for k, v in sorted(reasons.items())},
            "union_missed_lines@0.01": score_selection(variants["union@0.01"], gold)["missed_lines"]}


def build(store: ObjectStore, run_id: str) -> dict:
    meta, texts = label_meta(), source_texts()
    jobs, labels = [], []
    for job_id, info in sorted(meta.items()):
        text = texts.get(job_id) or "\n".join(r["text"] for r in info["lines"])  # extra jobs: lines are the text
        safe = "reg_" + sha256(job_id)[:20]
        jobs.append({"job_id": safe, "snapshot_id": SNAPSHOT, "title": info["title"], "company": info["company"],
                     "description_text": text, "content_hash": "sha256:" + sha256(text),
                     "source": {"ats": "html", "source_job_id": job_id, "url": ""}})
        labels.append({"job_id": safe, "label_job_id": job_id})
    data = jsonl(jobs)
    store.write_bytes(f"runs/{run_id}/parse_queue.jsonl", data)
    store.write_bytes(f"runs/{run_id}/regression_labels.jsonl", jsonl(labels))
    store.write_json(f"runs/{run_id}/summary.json", {
        "run_id": run_id, "parse_queue_key": f"runs/{run_id}/parse_queue.jsonl",
        "artifact_sha256": {"parse_queue": sha256(data)}, "decision_counts": {"parse": len(jobs)},
        "note": "regression corpus; not a preprocessing run"})
    return {"run_id": run_id, "jobs": len(jobs), "groups": dict(Counter(meta[j]["group"] for j in meta))}


def report(store: ObjectStore, run_id: str, statuses_key: str) -> dict:
    meta = label_meta()
    labels = {row["job_id"]: row["label_job_id"]
              for row in read_jsonl(store.read_bytes(f"runs/{run_id}/regression_labels.jsonl"))}
    statuses = store.read_json(statuses_key)
    levels, selected, quotes = {}, {}, {}
    rescued = {"lines": 0, "became_requirements": 0, "sample": []}
    for status in statuses:
        job_id = labels[status["job_id"]]
        if "level_key" in status:
            levels[job_id] = store.read_json(status["level_key"])
        if "result_key" in status:
            quotes[job_id] = _requirement_quotes(store.read_json(status["result_key"]))
        trace = status.get("attempt_key", "") + "/selection.json"
        if status["status"] == "parsed" and store.exists(trace):
            rows = store.read_json(trace)["lines"]
            selected[job_id] = {row["line_no"]: row["selected"] for row in rows}
            for row in rows:
                if row.get("cell") != "rescued":
                    continue
                used = [q for q in quotes.get(job_id, []) if _overlap(q, row["text"])]
                rescued["lines"] += 1
                rescued["became_requirements"] += bool(used)
                if len(rescued["sample"]) < 40:
                    rescued["sample"].append({"job_id": job_id, "line_no": row["line_no"], "reason": row["router_reason"],
                                              "score": row["score"], "text": row["text"][:160], "requirements": used})
    extraction = score_extraction(quotes, hand_labeled())
    return {"jobs": len(statuses), "status": dict(Counter(s["status"] for s in statuses)),
            "formats": dict(Counter(s.get("format", "classified") for s in statuses if "result_key" in s)),
            "review": dict(Counter(r for s in statuses for r in s.get("review_reasons", []))),
            "rejected_part_codes": dict(sum((Counter(s.get("rejected_part_codes", {})) for s in statuses), Counter())),
            "needs_review_rows": sum(s.get("needs_review_rows", 0) for s in statuses),
            "records": sum(s.get("record_count", 0) for s in statuses),
            "llm_calls": sum(s.get("llm_calls", 0) for s in statuses),
            "selection_test36": score_selection(selected, human_lines()),
            "rescued": rescued,
            "extraction_hand5": {"summary": _summary(extraction), "jobs": extraction},
            "level": score_level(levels, meta)}


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["baseline", "admission", "build", "report"])
    cli.add_argument("--store")
    cli.add_argument("--run-id")
    cli.add_argument("--statuses-key")
    cli.add_argument("--predictions", type=Path)
    cli.add_argument("--rescue-reasons", default=None, help="comma-separated; default: union_parser.RESCUABLE_REASONS")
    cli.add_argument("--output", type=Path, help="also write the JSON here")
    args = cli.parse_args()
    if args.command == "baseline":
        result = baseline()
    elif args.command == "admission":
        if not args.predictions:
            cli.error("admission needs --predictions (the classifier run's predictions.jsonl)")
        from union_parser import RESCUABLE_REASONS
        reasons = RESCUABLE_REASONS if args.rescue_reasons is None else tuple(
            r.strip() for r in args.rescue_reasons.split(",") if r.strip())
        result = admission(args.predictions, reasons)
    else:
        if not (args.store and args.run_id):
            cli.error(f"{args.command} needs --store and --run-id")
        store = ObjectStore(args.store)
        if args.command == "build":
            result = build(store, args.run_id)
        else:
            if not args.statuses_key:
                cli.error("report needs --statuses-key from the parse summary")
            result = report(store, args.run_id, args.statuses_key)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
