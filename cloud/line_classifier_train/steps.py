"""Steps of the line-classifier pipeline. Each step runs in its own container.

A step reads folders and writes one folder. On Vertex AI those folders are in
the bucket; on a laptop they are ordinary folders, so every step runs locally:

    python cloud/line_classifier_train/steps.py prepare --out /tmp/prepared
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from run import DATA, DATA_FILES  # the training job's own list of label files


def prepare(out: Path, data: Path = DATA) -> dict:
    """Check the labelled lines, then publish them with their hashes for the later steps."""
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

    # ponytail: the source is the copy of the label files inside the image.
    # Read new labels from the bucket here when labels stop arriving as commits.
    out.mkdir(parents=True, exist_ok=True)
    for name in DATA_FILES:
        shutil.copyfile(data / name, out / name)
    manifest = {
        "data_sha256": {name: hashlib.sha256((data / name).read_bytes()).hexdigest() for name in DATA_FILES},
        "lines_per_split": dict(Counter(row["split"] for row in rows)),
        "jobs_per_split": dict(Counter(next(iter(splits)) for splits in splits_of_job.values())),
        "test_gold_lines": len(gold),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"prepare: wrote {len(DATA_FILES)} files and manifest.json to {out}: "
          f"{manifest['lines_per_split']}", flush=True)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = parser.add_subparsers(dest="step", required=True)
    steps.add_parser("prepare").add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
