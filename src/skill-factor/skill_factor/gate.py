"""Validation gate: the co-occurrence model is served only when it beats the frequency baseline.

One function runs the whole check for one set of job postings:
    preprocess  - find skills in the postings, remove duplicate postings
    train       - fit both methods inside employer-grouped cross-validation (3 seeds x 5 folds)
    evaluate    - score hidden skills of held-out postings: Recall@3 and masked log loss
    gate        - compare the two methods with the thresholds below

The model is scored the way the app uses it (absent_known=False): it is told only the skills a
posting lists, never which skills are absent, and the vocabulary rule is the one the served fit uses.

Two callers use it: CI (`python -m skill_factor gate`, on the repository postings, so a code or
data change that breaks the model stops the deployment) and the API (on each new job release,
so a model that fails on new data is not shown).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .evaluate import run_cross_validated_comparison

# Thresholds. The first two are floors for the data: the intervals below come from resampling
# employers, so they mean little with few of them. The card shows a top-3 list, so the model must
# rank better than the baseline: the whole 95% interval of the Recall@3 gain is above zero. The card
# also shows probabilities, so they must not be worse than the baseline's: the model fails when the
# whole 95% interval of the log-loss change is above zero. No absolute Recall@3 floor: that number
# falls when the alias table knows more skills (0.58 with 26 skills, 0.37 with 60).
MIN_POSTINGS = 100
MIN_EMPLOYERS = 30               # employers with a posting that Recall@3 can be scored on
MIN_RECALL_AT_3_GAIN = 0.0       # lower end of the 95% interval must be above this
MAX_LOG_LOSS_CHANGE = 0.0        # lower end of the 95% interval must not be above this
SERVED_MIN_MENTIONS = 7          # build_dataset's vocabulary rule, used for the served fit


def decide(cross_validation: dict[str, Any]) -> dict[str, Any]:
    """The gate's report for one cross-validation result: every check, and passed = all of them.
    A number that could not be computed (NaN) fails its check and is reported as null."""
    summary = cross_validation["summary"]
    paired = cross_validation["cooccurrence_vs_frequency"]
    recall, loss = paired["recall_at_3_cooc_minus_freq"], paired["masked_log_loss_cooc_minus_freq"]
    postings = cross_validation["protocol"]["deduplicated_jobs"]

    def number(value: float) -> float | None:
        return round(value, 4) if math.isfinite(value) else None

    def known(stats: dict[str, Any]) -> bool:
        return all(math.isfinite(x) for x in [stats["delta_b_minus_a"], *stats["ci95"]])

    checks = [
        {"check": "postings", "value": postings, "rule": f"at least {MIN_POSTINGS}",
         "passed": postings >= MIN_POSTINGS},
        {"check": "employers", "value": recall["n_employers"], "rule": f"at least {MIN_EMPLOYERS}",
         "passed": recall["n_employers"] >= MIN_EMPLOYERS},
        {"check": "recall_at_3_gain", "value": number(recall["delta_b_minus_a"]),
         "ci95": [number(x) for x in recall["ci95"]], "rule": f"95% interval above {MIN_RECALL_AT_3_GAIN}",
         "passed": known(recall) and recall["ci95"][0] > MIN_RECALL_AT_3_GAIN},
        {"check": "masked_log_loss_change", "value": number(loss["delta_b_minus_a"]),
         "ci95": [number(x) for x in loss["ci95"]], "rule": f"95% interval not above {MAX_LOG_LOSS_CHANGE}",
         "passed": known(loss) and loss["ci95"][0] <= MAX_LOG_LOSS_CHANGE},
    ]
    return {
        "passed": all(check["passed"] for check in checks),
        "checks": checks,
        "metrics": {method: {"recall_at_3": number(summary[method]["recall_at_3"]),
                             "masked_log_loss": number(summary[method]["masked_log_loss"])}
                    for method in ("frequency", "cooccurrence")},
        "postings": postings,
        "employers": cross_validation["protocol"]["employers"],
        "folds": cross_validation["protocol"]["total_outer_evaluations"],
        "source_sha256": cross_validation["protocol"]["source_sha256"],
    }


def gate(repo_root: Path, *, jobs_path: Path | None = None, jds_path: Path | None = None) -> dict[str, Any]:
    """Preprocess, train, evaluate and decide, for the repository postings or one job release.
    Postings that cannot be evaluated (too few to make the folds, no skill in the vocabulary)
    give a failed report with the reason, not an exception."""
    try:
        return decide(run_cross_validated_comparison(repo_root, jobs_path=jobs_path, jds_path=jds_path,
                                                     absent_known=False, min_train_mentions=SERVED_MIN_MENTIONS))
    except Exception as exc:  # noqa: BLE001
        return {"passed": False, "checks": [], "error": f"{type(exc).__name__}: {str(exc)[:200]}"}


def as_markdown(report: dict[str, Any]) -> str:
    """The report as a short table, for the CI run summary."""
    lines = [f"### Skill model gate: {'PASS' if report['passed'] else 'FAIL'}", ""]
    if "error" in report:
        return "\n".join(lines + [f"The evaluation could not run: {report['error']}"]) + "\n"
    lines += [f"{report['postings']} unique postings, {report['employers']} employers, {report['folds']} held-out folds. "
              "Scored as the app uses the model: only the skills a posting lists are given.", "",
              "| Check | Value | 95% interval | Rule | Result |", "|---|---:|---|---|---|"]
    for check in report["checks"]:
        interval = "{} to {}".format(*check["ci95"]) if "ci95" in check else ""
        lines.append(f"| {check['check']} | {check['value']} | {interval} | {check['rule']} | "
                     f"{'pass' if check['passed'] else 'FAIL'} |")
    scores = report["metrics"]
    lines += ["", "| Method | Recall@3 | Masked log loss |", "|---|---:|---:|"]
    lines += [f"| {method} | {scores[method]['recall_at_3']} | {scores[method]['masked_log_loss']} |" for method in scores]
    return "\n".join(lines) + "\n"
