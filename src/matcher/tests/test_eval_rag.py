"""Paired benchmark aggregation must not hide missing labels or changed controls."""
from copy import deepcopy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_rag import aggregate  # noqa: E402


def result(rid, status, method="llm"):
    return {"requirement_id": rid, "status": status, "method": method,
            "evidence_ids": ["E1.1"] if status in ("supported", "partial") else [], "reason": "test"}


@pytest.fixture
def benchmark():
    gold = {"reviewed_by": "test", "resume": {"job": {
        "R1": {"gold": "supported", "also_ok": [], "why": "direct evidence"},
        "R2": {"gold": "partial", "also_ok": ["insufficient"], "why": "ambiguous depth"},
        "R3": {"gold": "uncertain", "also_ok": [], "why": "unverifiable employer fact"},
        "R4": {"gold": "insufficient", "also_ok": [], "why": "absent"},
    }}}
    output = {"resume": "resume", "job": "job"}
    for arm, states, action in (("baseline", ["partial", "partial", "supported", "insufficient"], "reframe"),
                               ("context", ["supported", "insufficient", "uncertain", "supported"], "apply")):
        rows = [result(f"R{i}", status) for i, status in enumerate(states, 1)]
        rows.append(result("R5", "supported", "alias"))
        output[arm] = {"match": {"results": rows, "recommendation": {"action": action}}}
    return gold, [output]


def test_paired_agreement_keeps_uncertain_and_acceptable_alternatives_explicit(benchmark):
    summary = aggregate(*benchmark)
    assert summary["pairs"] == 1
    assert summary["labeled_judgments_per_arm"] == 4
    assert summary["metrics"]["baseline"]["counts"] == {
        "strict": 2, "lenient": 0, "overclaim": 0, "underclaim": 1, "other": 1}
    assert summary["metrics"]["context"]["counts"] == {
        "strict": 2, "lenient": 1, "overclaim": 1, "underclaim": 0, "other": 0}
    assert summary["metrics"]["baseline"]["supported_when_only_uncertain_acceptable"] == 1
    assert summary["metrics"]["context"]["supported_when_only_uncertain_acceptable"] == 0
    assert summary["paired_acceptability"] == {
        "improved": 2, "worsened": 1, "both_acceptable": 1, "both_unacceptable": 0}
    assert summary["status_transitions"]["supported -> uncertain"] == 1
    assert summary["verdict_transitions"]["strict -> lenient"] == 1
    assert summary["identical_code_routed_results"] == 1
    assert summary["action_changes"] == [{"resume": "resume", "job": "job", "baseline": "reframe", "context": "apply"}]


@pytest.mark.parametrize("damage", ["missing_pair", "duplicate_pair", "missing_label", "duplicate_id", "changed_code", "changed_route"])
def test_invalid_or_incomplete_comparisons_fail_instead_of_shrinking_denominator(benchmark, damage):
    gold, outputs = deepcopy(benchmark)
    if damage == "missing_pair":
        outputs.clear()
    elif damage == "duplicate_pair":
        outputs.append(deepcopy(outputs[0]))
    elif damage == "missing_label":
        for arm in ("baseline", "context"):
            outputs[0][arm]["match"]["results"].pop(0)
    elif damage == "duplicate_id":
        for arm in ("baseline", "context"):
            outputs[0][arm]["match"]["results"].append(result("R1", "supported"))
    elif damage == "changed_code":
        outputs[0]["context"]["match"]["results"][-1]["status"] = "partial"
    else:
        for arm in ("baseline", "context"):
            outputs[0][arm]["match"]["results"][0]["method"] = "rule"
    with pytest.raises(ValueError):
        aggregate(gold, outputs)
