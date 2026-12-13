"""jd_sections copies the parser's duties-heading rule; this keeps the copy in step with the parser."""

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "shared"), str(REPO / "src" / "jd-parser")]

from jd_sections import duty_ids, has_required, is_duties_heading, is_duty  # noqa: E402

HAND = ["What you'll do", "WHAT YOU WILL DO:", "Responsibilities", "Key Responsibilities", "🚀 The Role",
        "About the role", "In this role, you will", "You will", "Duties", "Your mission (if you accept it):",
        "Minimum qualifications", "Preferred qualifications", "Nice to have", "About us", "Benefits",
        "Responsibilities: build dashboards", "What you'll bring", None, ""]


def repo_headings() -> list[str]:
    """Every section heading in the hand-labelled parsed JDs in the repo."""
    found = set()
    for p in (REPO / "data" / "labels" / "jd_requirements").glob("*.json"):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError):
            continue
        if isinstance(data, dict):
            found.update(q["section"] for q in data.get("requirements", []) if isinstance(q, dict) and q.get("section"))
    return sorted(found)


@pytest.mark.parametrize("heading", HAND + repo_headings())
def test_same_answer_as_the_parser(heading):
    cg_v5 = pytest.importorskip("cg_v5")
    want = bool(heading) and cg_v5._heading(heading) == "responsibility"
    assert is_duties_heading(heading) == want


def test_a_duty_is_a_preferred_line_under_a_duties_heading():
    jd = {"requirements": [
        {"id": "R1", "priority": "required", "section": "Requirements"},
        {"id": "R2", "priority": "preferred", "section": "What you'll do"},
        {"id": "R3", "priority": "preferred", "section": "Nice to have"},
        {"id": "R4", "priority": "eligibility", "section": "What you'll do"},
    ]}
    assert duty_ids(jd) == {"R2"} and has_required(jd)
    assert not is_duty({"priority": "preferred", "section": None})
    assert not has_required({"requirements": jd["requirements"][1:]})
