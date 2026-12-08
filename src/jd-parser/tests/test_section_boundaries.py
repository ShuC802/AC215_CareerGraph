"""Employer information must end qualifications without hiding applicant gates."""

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "schemas"), str(REPO / "src/jd-parser")]
from clause_router import route  # noqa: E402


@pytest.mark.parametrize("job_id", [
    "src:4e73407abe68fe49ec21",
    "src:d4145d95f60178abb57b",
    "src:0f9ed63af263ab170940",
])
def test_real_astera_compensation_section_adds_no_applicant_conditions(job_id):
    jobs = json.loads((REPO / "data/jobs/job.json").read_text(encoding="utf-8"))
    text = next(job["description_text"] for job in jobs if job["job_id"] == job_id)
    heading = "Internship experience and compensation"
    before, employer_information = text.split(heading, 1)
    assert employer_information.strip()
    expected, actual = route(before), route(text)

    # The real source's remaining pay/program/recruiting text adds no conditions.
    assert expected.requirements
    assert actual.requirements == expected.requirements
    assert actual.pending == expected.pending
    assert (heading, "heading") in actual.ignored
    assert all(req.source_quote in text for req in actual.requirements)


@pytest.mark.parametrize("heading", [
    "Internship experience and compensation",
    "INTERNSHIP EXPERIENCE AND COMPENSATION:",
])
def test_boundary_preserves_skills_explicit_gates_and_later_qualifications(heading):
    text = "\n".join([
        "Qualifications",
        "Knowledge of compensation analysis",
        heading,
        "This internship pays $35 per hour.",
        "We encourage everyone with relevant experience to apply.",
        "Applicants must have work authorization.",
        "Applicants must have a GPA of 3.0.",
        "Location: Boston",
        "Preferred qualifications",
        "Knowledge of SQL",
    ])
    actual = route(text)

    assert [(req.source_quote, req.priority) for req in actual.requirements] == [
        ("Knowledge of compensation analysis", "required"),
        ("Applicants must have work authorization.", "eligibility"),
        ("Applicants must have a GPA of 3.0.", "eligibility"),
        ("Location: Boston", "eligibility"),
        ("Knowledge of SQL", "preferred"),
    ]
    assert not actual.pending


@pytest.mark.parametrize("condition", [
    "Internship experience and compensation analysis are required.",
    "Internship experience and compensation: knowledge of salary analysis required.",
])
def test_similar_applicant_conditions_are_not_section_headings(condition):
    actual = route("Qualifications\n" + condition)
    assert [(req.source_quote, req.priority) for req in actual.requirements] == [
        (condition, "required"),
    ]
    assert not actual.pending
