"""Make blind labeling sheets for the human test set (no parser or LLM labels shown).

The test jobs are split between two labelers by job, so each person labels whole job descriptions.
A few jobs go to both people, so we can measure how often two humans agree.

Run from the repository root, after export_lines.py:
    uv run --project src/matcher python src/line-classifier/make_label_sheet.py

Outputs (data/labels/lines/):
    test_sheet_A.csv, test_sheet_B.csv   fill label_human with 1 or 0; notes when unsure
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/labels/lines"
FIELDS = ["line_id", "job_id", "company", "title", "line_no", "section_heading", "text", "label_human", "notes"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lines", default=OUT / "lines.jsonl", type=Path)
    ap.add_argument("--overlap", type=int, default=3, help="jobs labeled by both people (agreement check)")
    args = ap.parse_args()

    rows = [json.loads(x) for x in args.lines.read_text(encoding="utf-8").splitlines() if x.strip()]
    jobs = OrderedDict()
    for r in rows:
        if r["split"] == "test":
            jobs.setdefault(r["job_id"], []).append(r)

    # Alternate jobs between A and B (balanced by line count), then give the first few to both.
    ids = sorted(jobs, key=lambda j: -len(jobs[j]))
    a, b, na, nb = [], [], 0, 0
    for j in ids:
        if na <= nb:
            a.append(j)
            na += len(jobs[j])
        else:
            b.append(j)
            nb += len(jobs[j])
    shared = a[: args.overlap // 2 + args.overlap % 2] + b[: args.overlap // 2]
    sheets = {"A": a + [j for j in shared if j not in a], "B": b + [j for j in shared if j not in b]}

    for name, job_ids in sheets.items():
        path = OUT / f"test_sheet_{name}.csv"
        if path.exists():
            print(f"{path} already exists; not overwriting (it may contain labels). Delete it to regenerate.")
            continue
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for j in job_ids:
                for r in jobs[j]:
                    w.writerow({k: r.get(k, "") for k in FIELDS} | {"label_human": "", "notes": ""})
        n = sum(len(jobs[j]) for j in job_ids)
        print(f"{path.name}: {len(job_ids)} jobs, {n} lines")
    print(f"Shared jobs (labeled by both, for agreement): {', '.join(shared)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
