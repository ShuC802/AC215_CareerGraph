"""Validation gate: the co-occurrence model is served only when it beats the frequency baseline.

One function runs the whole check for one set of job postings:
    preprocess  - find skills in the postings, remove duplicate postings
    train       - fit both methods inside employer-grouped cross-validation (3 seeds x 5 folds)
    evaluate    - score hidden skills of held-out postings: Recall@3 and masked log loss
    gate        - compare the two methods with the thresholds below

Two callers use it: CI (`python -m skill_factor gate`, on the repository postings, so a code or
data change that breaks the model stops the deployment) and the API (on each new job release,
so a model that fails on new data is not shown).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .evaluate import run_cross_validated_comparison

# Thresholds. The first is a floor for the data; the other two say "better than the baseline,
# with 95% confidence": the interval of the paired difference (employers resampled) must not
# contain zero. No absolute Recall@3 floor: that number depends on how many skills the alias
# table knows (0.68 with 26 skills, 0.41 with 60), while the gain over the baseline does not.
MIN_POSTINGS = 100
MIN_RECALL_AT_3_GAIN = 0.0       # lower end of the 95% interval must be above this
MAX_LOG_LOSS_CHANGE = 0.0        # upper end of the 95% interval must be below this


def decide(cross_validation: dict[str, Any]) -> dict[str, Any]:
    """The gate's report for one cross-validation result: every check, and passed = all of them."""
    summary = cross_validation["summary"]
    paired = cross_validation["cooccurrence_vs_frequency"]
    recall, loss = paired["recall_at_3_cooc_minus_freq"], paired["masked_log_loss_cooc_minus_freq"]
    postings = cross_validation["protocol"]["deduplicated_jobs"]
    checks = [
        {"check": "postings", "value": postings, "rule": f"at least {MIN_POSTINGS}",
         "passed": postings >= MIN_POSTINGS},
        {"check": "recall_at_3_gain", "value": round(recall["delta_b_minus_a"], 4),
         "ci95": [round(x, 4) for x in recall["ci95"]],
         "rule": f"95% interval above {MIN_RECALL_AT_3_GAIN}", "passed": recall["ci95"][0] > MIN_RECALL_AT_3_GAIN},
        {"check": "masked_log_loss_change", "value": round(loss["delta_b_minus_a"], 4),
         "ci95": [round(x, 4) for x in loss["ci95"]],
         "rule": f"95% interval below {MAX_LOG_LOSS_CHANGE}", "passed": loss["ci95"][1] < MAX_LOG_LOSS_CHANGE},
    ]
    return {
        "passed": all(check["passed"] for check in checks),
        "checks": checks,
        "metrics": {method: {"recall_at_3": round(summary[method]["recall_at_3"], 4),
                             "masked_log_loss": round(summary[method]["masked_log_loss"], 4)}
                    for method in ("frequency", "cooccurrence")},
        "postings": postings,
        "employers": cross_validation["protocol"]["employers"],
        "folds": cross_validation["protocol"]["total_outer_evaluations"],
        "source_sha256": cross_validation["protocol"]["source_sha256"],
    }


def gate(repo_root: Path, *, jobs_path: Path | None = None, jds_path: Path | None = None) -> dict[str, Any]:
    """Preprocess, train, evaluate and decide, for the repository postings or one job release."""
    return decide(run_cross_validated_comparison(repo_root, jobs_path=jobs_path, jds_path=jds_path))


def as_markdown(report: dict[str, Any]) -> str:
    """The report as a short table, for the CI run summary."""
    lines = [f"### Skill model gate: {'PASS' if report['passed'] else 'FAIL'}", "",
             f"{report['postings']} unique postings, {report['employers']} employers, {report['folds']} held-out folds.", "",
             "| Check | Value | 95% interval | Rule | Result |", "|---|---:|---|---|---|"]
    for check in report["checks"]:
        interval = "{} to {}".format(*check["ci95"]) if "ci95" in check else ""
        lines.append(f"| {check['check']} | {check['value']} | {interval} | {check['rule']} | "
                     f"{'pass' if check['passed'] else 'FAIL'} |")
    scores = report["metrics"]
    lines += ["", "| Method | Recall@3 | Masked log loss |", "|---|---:|---:|"]
    lines += [f"| {method} | {scores[method]['recall_at_3']} | {scores[method]['masked_log_loss']} |" for method in scores]
    return "\n".join(lines) + "\n"
