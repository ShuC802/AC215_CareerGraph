"""MS2 parser with classifier admission: the rules' decisions plus classifier rescue.

One admission decision per line, never two filters in a row:

    rules keep (rule extraction or model review)   -> kept, as in MS2
    rules ignore, classifier score >= threshold    -> rescued: model review
    rules ignore, classifier score <  threshold    -> ignored, as in MS2

Rescue only overturns the listed ignore reasons. Headings are structure; the
"no fixed credential/minimum" lines deliberately remove a gate. Lines the rules keep
are never dropped, so the result can only add evidence relative to MS2; the model
still returns no parts for a rescued line that is not an applicant condition.
Which reasons are rescuable is a measured choice (scripts/parse_regression.py admission).
"""
from __future__ import annotations

from candidate_selection import validate_predictions
from jd_parser import PARSER_VERSION, parse_job
from models import JDRequirements

UNION_VERSION = "router-classifier-union-v1"
DEFAULT_THRESHOLD = 0.01
# "boilerplate" (EEO, benefits) is left out until the admission table shows it helps.
RESCUABLE_REASONS = ("no requirement signal", "responsibility section", "responsibility",
                     "discard section", "discard")


def admission_trace(description: str, decisions: dict, scores: dict | None, threshold: float) -> list[dict]:
    """Per-line record of who decided what; the selection trace and the measurement input."""
    rows = []
    for number, raw in enumerate(description.splitlines(), 1):
        if number not in decisions:
            continue
        decision, reason = decisions[number]
        score = None if scores is None else scores.get(number)
        high = score is not None and score >= threshold
        rows.append({"line_no": number, "text": raw.strip(), "router": decision, "router_reason": reason,
                     "score": score, "selected": decision in {"kept", "rescued"},
                     "cell": ("both" if decision == "kept" and high else "rule_only" if decision == "kept"
                              else "rescued" if decision == "rescued"
                              else "classifier_only_not_rescuable" if high else "neither")})
    return rows


def parse_union(job, client, *, model: str, predictions: dict | None, threshold: float = DEFAULT_THRESHOLD,
                rescue_reasons=RESCUABLE_REASONS) -> tuple[JDRequirements, list[dict]]:
    """predictions=None is the MS2 baseline (rules only), through the same code path."""
    scores = None if predictions is None else validate_predictions(job.description_text, predictions)
    reasons = frozenset(rescue_reasons)

    def rescue(line_no: int, reason: str) -> bool:
        return scores is not None and reason in reasons and scores.get(line_no, 0.0) >= threshold

    routed = {}
    result = parse_job(job, client, model=model, rescue=rescue, on_route=lambda r: routed.setdefault("r", r))
    return result, admission_trace(job.description_text, routed["r"].decisions, scores, threshold)


__all__ = ["DEFAULT_THRESHOLD", "PARSER_VERSION", "RESCUABLE_REASONS", "UNION_VERSION",
           "admission_trace", "parse_union"]
