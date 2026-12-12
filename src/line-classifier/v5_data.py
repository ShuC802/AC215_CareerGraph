"""Training data for the v5 line classifier: load, check, and describe it.

Files (data/line-classifier/v5/, uploaded to TRAIN_DATA_URI by scripts/setup.sh train):
  lines_539_v2.jsonl.gz   one row per JD line (from cg_v5.prepare), with job_id and split
  labels3_v5.jsonl.gz     {"job_id", "labels": {line_id: "" | any of "G", "S", "I"}}
The split is by employer and fixed in the lines file; training never re-splits.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

KINDS = "GSI"                       # G threshold, S skill, I job info
SPLITS = ("train", "val", "test")
LINES = "lines_539_v2.jsonl.gz"
LABELS = "labels3_v5.jsonl.gz"
DATA_FILES = (LINES, LABELS)


class DataError(ValueError):
    """The training data breaks a rule that would make the scores meaningless."""


def read_jsonl_gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load(data_dir: Path) -> tuple[list[dict], dict[str, str]]:
    """Rows of the lines file (labelled ones only, file order) and {line_id: label letters}."""
    label: dict[str, str] = {}
    for d in read_jsonl_gz(data_dir / LABELS):
        label.update(d["labels"])
    rows = [r for r in read_jsonl_gz(data_dir / LINES) if r["line_id"] in label]
    return rows, label


def targets(letters: str) -> list[float]:
    return [float(k in letters) for k in KINDS]


def split_rows(rows: list[dict]) -> dict[str, list[dict]]:
    return {s: [r for r in rows if r["split"] == s] for s in SPLITS}


def check(data_dir: Path) -> dict:
    """Raise DataError if a rule is broken; otherwise return the counts recorded in the manifest."""
    all_rows = read_jsonl_gz(data_dir / LINES)
    rows, label = load(data_dir)
    problems = []
    if len(rows) != len(all_rows):
        problems.append(f"{len(all_rows) - len(rows)} lines have no label")
    bad = sorted({v for v in label.values() if set(v) - set(KINDS)})
    if bad:
        problems.append(f"labels other than {KINDS}: {bad[:5]}")
    job_splits = defaultdict(set)
    for r in all_rows:
        job_splits[r["job_id"]].add(r["split"])
    leaks = [j for j, s in job_splits.items() if len(s) > 1]
    if leaks:
        problems.append(f"{len(leaks)} JDs appear in more than one split, e.g. {leaks[0]}")
    unknown = {r["split"] for r in all_rows} - set(SPLITS)
    if unknown:
        problems.append(f"unknown splits {sorted(unknown)}")
    parts = split_rows(rows)
    for s in SPLITS:
        if not parts[s]:
            problems.append(f"split {s} is empty")
    if problems:
        raise DataError("; ".join(problems))
    return {
        "lines": len(rows),
        "jobs": len(job_splits),
        "lines_per_split": {s: len(parts[s]) for s in SPLITS},
        "jobs_per_split": {s: len({r["job_id"] for r in parts[s]}) for s in SPLITS},
        "positives": {s: dict(Counter(k for r in parts[s] for k in label[r["line_id"]])) for s in SPLITS},
    }


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(data_dir: Path, out: Path) -> dict:
    """Check the data, copy it to `out` with manifest.json (file hashes and counts)."""
    counts = check(data_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in DATA_FILES:
        shutil.copyfile(data_dir / name, out / name)
    manifest = {"data_sha256": {name: sha256(out / name) for name in DATA_FILES}, **counts}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def verify(prepared: Path) -> dict:
    """Re-check the prepared folder against its manifest (a later step must read the same bytes)."""
    manifest = json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["data_sha256"].items():
        if sha256(prepared / name) != digest:
            raise DataError(f"{name} changed after prepare")
    return manifest
