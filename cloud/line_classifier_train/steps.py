"""Steps of the line-classifier pipeline. Each step runs in its own container.

A step reads folders and writes one folder. On Vertex AI those folders are in
the bucket; on a laptop they are ordinary folders, so every step runs locally:

    python cloud/line_classifier_train/steps.py prepare --out /tmp/prepared
    python cloud/line_classifier_train/steps.py train --prepared /tmp/prepared --out /tmp/model
    python cloud/line_classifier_train/steps.py evaluate --prepared /tmp/prepared --model /tmp/model \
        --out /tmp/report --min-f1 0.88
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

# The training job's own data list, hash function and training command.
from run import DATA, DATA_FILES, ROOT, data_hashes, training_command


def prepare(out: Path, data: Path = DATA) -> dict:
    """Check the labelled lines, then record their hashes for the later steps."""
    rows = [json.loads(line) for name in ("lines.jsonl", "extra_lines.jsonl")
            for line in (data / name).read_text(encoding="utf-8").splitlines() if line.strip()]

    # Lines of one posting look alike. A posting in two splits would let the
    # model see test postings while it trains, and the test score would be too high.
    splits_of_job = defaultdict(set)
    for row in rows:
        splits_of_job[row["job_id"]].add(row["split"])
    mixed = sorted(job for job, splits in splits_of_job.items() if len(splits) > 1)
    if mixed:
        raise SystemExit(f"prepare: {len(mixed)} jobs are in more than one split, for example {mixed[0]}")

    # The human labels are the test answers. If lines.jsonl is exported again
    # with new splits, some of those lines could move into training.
    split_of_line = {row["line_id"]: row["split"] for row in rows}
    with open(data / "test_draft.csv", encoding="utf-8-sig", newline="") as stream:
        gold = [row["line_id"] for row in csv.DictReader(stream)]
    stray = [line_id for line_id in gold if split_of_line.get(line_id) != "test"]
    if stray:
        raise SystemExit(f"prepare: {len(stray)} human-labelled lines are not in the test split, "
                         f"for example {stray[0]}")

    # ponytail: train.py reads its label files from a fixed folder inside the
    # image, so the data is handed over by hash, not by copy. Give train.py a
    # data-folder option when labels must come from outside the image.
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "data_sha256": {name: hashlib.sha256((data / name).read_bytes()).hexdigest() for name in DATA_FILES},
        "lines_per_split": dict(Counter(row["split"] for row in rows)),
        "jobs_per_split": dict(Counter(next(iter(splits)) for splits in splits_of_job.values())),
        "test_gold_lines": len(gold),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"prepare: checked {len(DATA_FILES)} files, wrote {out}/manifest.json: "
          f"{manifest['lines_per_split']}", flush=True)
    return manifest


def check_data(prepared: Path) -> None:
    """Stop unless the label files in this container are the ones prepare checked."""
    checked = json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))["data_sha256"]
    if checked != data_hashes():
        raise SystemExit("the label files here are not the ones the prepare step checked")


def train(prepared: Path, out: Path) -> None:
    """Fit model 1 (TF-IDF + logistic regression) with the training job's own command."""
    check_data(prepared)
    out.mkdir(parents=True, exist_ok=True)
    # ponytail: model 1 only, because it trains on a CPU. Model 3 needs a GPU
    # step and export_finetuned.py; add them when this runs in a project with a GPU.
    subprocess.run(training_command("tfidf", out, smoke=False), cwd=ROOT, check=True)


def evaluate(prepared: Path, model: Path, out: Path, min_f1: float) -> dict:
    """Score the model on the human-labelled test lines. Fail the run if F1 is below min_f1."""
    check_data(prepared)
    predictions = sorted(model.glob("*/predictions.jsonl"))
    if len(predictions) != 1:
        raise SystemExit(f"evaluate: expected one model folder in {model}, found {len(predictions)}")
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(ROOT / "src/line-classifier/evaluate.py"),
                    "--models", str(predictions[0]), "--out", str(out)], cwd=ROOT, check=True)
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    result = report["systems"][f"model: {predictions[0].parent.name}"]
    if result["coverage"] != 1:
        raise SystemExit("evaluate: the predictions do not cover every test line")
    # The report is already written, so a failed run can still be inspected.
    if result["f1"] < min_f1:
        raise SystemExit(f"evaluate: FAIL, test F1 {result['f1']} is below the required {min_f1}")
    print(f"evaluate: PASS, test F1 {result['f1']} (required {min_f1}), "
          f"precision {result['precision']}, recall {result['recall']}", flush=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = parser.add_subparsers(dest="step", required=True)
    steps.add_parser("prepare").add_argument("--out", type=Path, required=True)
    step = steps.add_parser("train")
    step.add_argument("--prepared", type=Path, required=True)
    step.add_argument("--out", type=Path, required=True)
    step = steps.add_parser("evaluate")
    step.add_argument("--prepared", type=Path, required=True)
    step.add_argument("--model", type=Path, required=True)
    step.add_argument("--out", type=Path, required=True)
    step.add_argument("--min-f1", type=float, required=True,
                      help="lowest acceptable F1 on the human-labelled test lines")
    args = parser.parse_args()
    if args.step == "prepare":
        prepare(args.out)
    elif args.step == "train":
        train(args.prepared, args.out)
    else:
        evaluate(args.prepared, args.model, args.out, args.min_f1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
