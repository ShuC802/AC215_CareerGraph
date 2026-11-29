"""Exercise the retained MS2 batch and qualification contracts."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "schemas"), str(ROOT / "shared"), str(ROOT / "src/jd-parser")]
from jd_parser import parse_job  # noqa: E402
from parse_jobs import parse_jobs  # noqa: E402
from qualification_terms import degree_grounded, minimum_years, year_mentions  # noqa: E402
from skill_rules import parse_skill_list  # noqa: E402


def test_batch_parse_reuses_same_snapshot_without_a_second_model_call(tmp_path):
    text = "Qualifications\nProficiency in SQL"
    job = {
        "job_id": "fixture:sql", "snapshot_id": "snap_2026-11-29", "company": "Fixture Co",
        "title": "Data Analyst", "location": "Boston", "role_family": "DA", "level": "new_grad",
        "first_seen_at": None, "posted_at": None, "description_text": text,
        "content_hash": "sha256:" + hashlib.sha256(text.encode()).hexdigest(),
        "source": {"ats": "html", "source_job_id": "sql", "url": "https://example.test/sql"},
    }
    source = tmp_path / "job.json"
    source.write_text(json.dumps(job), encoding="utf-8")

    class NoModelCalls:
        models = SimpleNamespace(generate_content=lambda **_: pytest.fail("local SQL rule should not call the model"))

    first, second, db = tmp_path / "first.jsonl", tmp_path / "second.jsonl", tmp_path / "progress.sqlite"
    parse_jobs(source, first, NoModelCalls(), model="fixture", db_path=db)
    parse_jobs(source, second, NoModelCalls(), model="fixture", db_path=db)
    assert first.read_text(encoding="utf-8") == second.read_text(encoding="utf-8")
    result = json.loads(first.read_text(encoding="utf-8"))
    assert [(row["kind"], row["source_quote"]) for row in result["requirements"]] == [
        ("skill", "Proficiency in SQL")]
    with pytest.raises(FileExistsError):
        parse_jobs(source, first, NoModelCalls(), model="fixture", db_path=db)
    with pytest.raises(ValueError, match="limit must be positive"):
        parse_jobs(source, tmp_path / "third.jsonl", NoModelCalls(), model="fixture", limit=0)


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
