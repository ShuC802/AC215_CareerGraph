"""Run the full local evaluation and print the result as JSON: `python -m skill_factor`."""

import json
from pathlib import Path

from .data import build_dataset
from .evaluate import compare_models, run_cross_validated_comparison, tune_and_fit_all

REPO_ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    ds = build_dataset(REPO_ROOT)
    models, tuning = tune_and_fit_all(ds)
    cross_validation = run_cross_validated_comparison(REPO_ROOT)
    cross_validation.pop("folds")  # per-fold detail; the summary and the paired comparison stay
    print(json.dumps({
        "selected_hyperparameters": {m: r["selected_hyperparameters"] for m, r in tuning.items()},
        "single_split": compare_models(models, tuning, ds.test_instances, seed=ds.seed),
        "cross_validation": cross_validation,
    }, indent=2))


if __name__ == "__main__":
    main()
