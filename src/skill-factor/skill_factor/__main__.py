"""`python -m skill_factor`: run the full local evaluation and print the result as JSON.
`python -m skill_factor gate [--report FILE]`: run the validation gate; exit code 1 when it fails."""

import argparse
import json
import os
import sys
from pathlib import Path

from .data import build_dataset
from .evaluate import compare_models, run_cross_validated_comparison, tune_and_fit_all
from .gate import as_markdown, gate

REPO_ROOT = Path(__file__).resolve().parents[3]


def evaluation() -> None:
    ds = build_dataset(REPO_ROOT)
    models, tuning = tune_and_fit_all(ds)
    cross_validation = run_cross_validated_comparison(REPO_ROOT)
    cross_validation.pop("folds")  # per-fold detail; the summary and the paired comparison stay
    print(json.dumps({
        "selected_hyperparameters": {m: r["selected_hyperparameters"] for m, r in tuning.items()},
        "single_split": compare_models(models, tuning, ds.test_instances, seed=ds.seed),
        "cross_validation": cross_validation,
    }, indent=2))


def run_gate(report_file: Path | None) -> int:
    report = gate(REPO_ROOT)
    print(as_markdown(report))
    if report_file:
        report_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if os.environ.get("GITHUB_STEP_SUMMARY"):          # shown on the CI run page
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
            summary.write(as_markdown(report))
    return 0 if report["passed"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="skill_factor")
    parser.add_argument("command", nargs="?", choices=["gate"], help="omit for the full evaluation")
    parser.add_argument("--report", type=Path, help="gate: also write the report to this JSON file")
    args = parser.parse_args(argv)
    if args.command == "gate":
        return run_gate(args.report)
    evaluation()
    return 0


if __name__ == "__main__":
    sys.exit(main())
