"""Employer boilerplate is removed before matching; real requirements are kept."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from boilerplate import is_boilerplate, strip_boilerplate  # noqa: E402

# Quotes seen as "requirements" in real releases (2026-11-29 and 2026-12-01).
BOILERPLATE = [
    "Riskified is deeply committed to the principle of equal opportunity for all individuals.",
    "If you are a person with a disability and need a reasonable accommodation to use our search tools",
    "Expected annual base salary range:",
    "Anticipated Weekly Hours",
    "Accessibility",
    "Accessibility Accommodation",
    "Zoox also offers a comprehensive package of benefits, including paid time off (e.g. sick leave)",
    "Expedia Group is committed to providing an inclusive and accessible recruiting experience.",
    "HPE is committed to creating an inclusive and accessible workplace and encourages applications",
    "Pay Range: $27.75 - $54.30/hour",
    "$110,000 - $170,000",
    "The Job Description is intended to be a general representation of the responsibilities",
    "Your privacy matters to us. By applying, you acknowledge that you've reviewed our Candidate Privacy Notice.",
    "Masco Corporation is an E-Verify employer.",
    "Anthropic is a public benefit corporation headquartered in San Francisco.",
    "Need accommodation? Just let us know - we've got you.",
]

# Real requirements that share a word with boilerplate.
REQUIREMENTS = [
    "3+ years of industry experience in applied ML/AI, inclusive of an MS or PhD in Computer Science",
    "Awareness of inclusive design principles and a willingness to learn more",
    "Strong foundational knowledge of Workers Compensation line of business is a plus.",
    "Optimize user experience, latency, reliability, accessibility, and cost.",
    "Working knowledge of International Classification of Diseases (ICD) and its use in healthcare and health insurance",
    "Experience communicating the benefits and risks of models to stakeholders",
    "Must be authorized to work in the United States without sponsorship",
    "2+ years of experience with SQL and Python",
]


@pytest.mark.parametrize("quote", BOILERPLATE)
def test_boilerplate_is_detected(quote):
    assert is_boilerplate(quote)


@pytest.mark.parametrize("quote", REQUIREMENTS)
def test_real_requirements_are_kept(quote):
    assert not is_boilerplate(quote)


def test_strip_keeps_order_and_reports_removed():
    jd = {"job_id": "j", "requirements": [
        {"id": "R1", "source_quote": REQUIREMENTS[7]},
        {"id": "R2", "source_quote": BOILERPLATE[2]},
        {"id": "R3", "source_quote": REQUIREMENTS[0]},
    ]}
    kept, removed = strip_boilerplate(jd)
    assert [r["id"] for r in kept["requirements"]] == ["R1", "R3"]
    assert [r["id"] for r in removed] == ["R2"]
    assert len(jd["requirements"]) == 3          # the catalog's copy is not changed
