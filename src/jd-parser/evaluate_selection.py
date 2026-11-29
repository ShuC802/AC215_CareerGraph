"""Offline candidate-admission regression, not a structured-extraction benchmark."""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "schemas"))
from candidate_selection import SkillVocabulary, select_lines  # noqa: E402 - schema path bootstrap


def evaluate(fixture_path: Path) -> dict:
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    jobs = {job["job_id"]: job for job in json.loads((ROOT / "data/jobs/job.json").read_text(encoding="utf-8"))}
    lines = {row["line_id"]: row for row in map(json.loads, (ROOT / "data/labels/lines/lines.jsonl").open(encoding="utf-8"))}
    with (ROOT / "data/labels/lines/test_draft.csv").open(encoding="utf-8-sig", newline="") as file:
        gold = list(csv.DictReader(file))
    if set(fixture["jobs"]) != {row["job_id"] for row in gold}:
        raise ValueError("Fixture jobs must match the full original 36-job test set")
    selected, counts = {}, {k: Counter() for k in ["old_parser", "native_keep", "score_001", "score_001_rescue"]}
    vocabulary = SkillVocabulary()
    for jid, stored in fixture["jobs"].items():
        text = jobs[jid]["description_text"]
        if hashlib.sha256(text.encode()).hexdigest() != stored["source_sha256"]:
            raise ValueError("Benchmark source changed: " + jid)
        response = {"model": fixture["model"], "lines": [{"line_no": int(n), "score": score,
            "text": lines[f"{jid}#L{n}"]["text"]} for n, score, _ in stored["scores"]]}
        selection = select_lines(text, response, vocabulary=vocabulary)
        selected[jid] = {row.line_no: row for row in selection.lines}
    for row in gold:
        source, jid, n = lines[row["line_id"]], row["job_id"], int(row["line_no"])
        scored = selected[jid][n]
        native = next(keep for number, _, keep in fixture["jobs"][jid]["scores"] if number == n)
        # Context/OR support is preserved in artifacts, not counted as an applicant requirement.
        predictions = {"old_parser": bool(source["parser_kept"]), "native_keep": native,
            "score_001": scored.score >= 0.01 and not scored.is_heading and scored.text.casefold() != "or",
            "score_001_rescue": scored.selected and scored.reason != "qualification_connector"}
        y = int(row["label_human"])
        for policy, keep in predictions.items():
            counts[policy]["tp" if y and keep else "fn" if y else "fp" if keep else "tn"] += 1
    for count in counts.values():
        tp, fp, fn = count["tp"], count["fp"], count["fn"]
        count["precision"] = tp / (tp + fp) if tp + fp else 0
        count["recall"] = tp / (tp + fn) if tp + fn else 0
        count["f1"] = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0
    return {"scope": "Fixed 36-job line-admission regression; no LLM or new model calls; not unseen-data performance",
        "jobs": len(selected), "lines": len(gold), "metrics": counts}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fixture", type=Path, default=Path(__file__).parent / "tests/fixtures/model3_test_scores.json")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    report = evaluate(args.fixture)
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as file:
            file.write(text + "\n")
    print(text)
