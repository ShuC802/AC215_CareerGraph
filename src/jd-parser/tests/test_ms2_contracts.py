"""Exercise the retained MS2 batch and qualification contracts."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "schemas"), str(ROOT / "shared"), str(ROOT / "src/jd-parser")]
from jd_parser import parse_job  # noqa: E402
from qualification_terms import degree_grounded, minimum_years, year_mentions  # noqa: E402
from skill_rules import parse_skill_list  # noqa: E402


def test_explicit_skill_lists_preserve_and_or_and_preferred_priority():
    rows = parse_skill_list("Required skills:\n- Python and SQL\nPreferred skills:\n- Spark or Scala")
    assert rows is not None
    assert [(row.priority, row.skills_any_of[0].raw, row.source_quote) for row in rows] == [
        ("required", "Python", "Python and SQL"),
        ("required", "SQL", "Python and SQL"),
        ("preferred", "Spark", "Spark or Scala")]
    assert parse_skill_list("Required skills:\n- Python, SQL and Spark") is None
    assert parse_skill_list("Required skills:\nBuild dashboards") is None


def test_year_and_degree_evidence_excludes_maxima_and_recognizes_spelling():
    text = "Bachelor's degree and two to four years of experience; up to 5 years in tooling"
    assert minimum_years(text) == [2.0]
    assert [(mention.value, mention.upper_bound) for mention in year_mentions(text)] == [
        (2.0, False), (5.0, True)]
    assert degree_grounded("bachelor", text)
    assert not degree_grounded("master", text)
    assert degree_grounded("master", "MBA or graduate degree")
    assert degree_grounded("phd", "Doctorate in computer science")
    assert degree_grounded("any", "")
    assert minimum_years("v2 years of history; 3 years of experience") == [3.0]


def test_qualification_paths_remain_source_grounded_and_uncertain():
    text = "Qualifications\nBachelor's degree or 3 years of experience"

    class Client:
        models = None

        def __init__(self):
            self.models = self

        def generate_content(self, *, model, contents, config):
            clauses = json.loads(contents)["clauses"]
            return SimpleNamespace(text=json.dumps({"items": [
                {"clause_id": clause["clause_id"], "paths": [
                    {"quote": "Bachelor's degree", "degree": "bachelor", "min_years": None},
                    {"quote": "3 years of experience", "degree": "any", "min_years": 3},
                ]} for clause in clauses]}))

    job = SimpleNamespace(job_id="fixture:qualification", snapshot_id="snap_2026-11-29",
                          description_text=text)
    result = parse_job(job, Client(), model="fixture")
    assert len(result.requirements) == 1
    requirement = result.requirements[0]
    assert requirement.kind == "qualification"
    assert requirement.source_quote == "Bachelor's degree or 3 years of experience"
    assert [(path.degree, path.min_years) for path in requirement.qualification_any_of] == [
        ("bachelor", None), ("any", 3)]
