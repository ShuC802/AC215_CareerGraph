"""Offline behavior tests for the opt-in MS4 logic; no cloud/model calls."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "schemas"), str(ROOT / "src/jd-parser")]
from candidate_selection import SkillVocabulary, rescue_reason, select_lines  # noqa: E402 - test module paths
from classified_parser import blocks, parse_selected  # noqa: E402 - test module paths


@pytest.mark.parametrize("degree,text", [
    ("bachelor", "B.S. in Computer Science"), ("bachelor", "B.A. in Statistics"),
    ("bachelor", "B.Sc. in Mathematics"), ("master", "M.S. in Computer Science"),
    ("master", "M.S in Computer Science"), ("master", "M.A. in Statistics"),
    ("master", "M.Sc. in Mathematics"), ("phd", "Ph.D. in Computer Science"),
])
def test_dotted_degree_abbreviations_are_grounded(degree, text):
    from classified_parser import Block, ExtractedPart, ground
    part = ExtractedPart(category="candidate_requirement", source_quote=text,
        priority="required", kind="education", qualification_any_of=[{"degree": degree, "min_years": None}])
    assert ground(part, Block("C1", text, [1], "Requirements", "required")).source_quote == text
    with pytest.raises(ValueError, match="degree is not grounded"):
        ground(part.model_copy(update={"source_quote": "No degree required"}),
               Block("C1", "No degree required", [1], "Requirements", "required"))


def test_one_invalid_part_is_rejected_without_discarding_the_batch():
    from classified_parser import Block, decode_batch
    text = "Experience with SQL"
    payload = {"items": [{"candidate_id": "C19", "parts": [
        {"category": "candidate_requirement", "source_quote": text, "priority": "required",
         "kind": "experience", "skill_groups": [["SQL"]]},
        {"category": "candidate_requirement", "source_quote": text, "priority": "required",
         "kind": "skill", "skill_groups": [["sql"]], "status": "resolved"}]}]}
    parts, empty, rejected = decode_batch(json.dumps(payload), [Block("C19", text, [19], "Requirements", "required")])
    assert [p.skill_groups for p, _ in parts] == [[["SQL"]]]  # source spelling restored
    assert rejected[0]["candidate_id"] == "C19" and rejected[0]["code"] == "invalid_part"
    assert "kind=experience requires skill_groups=null" in rejected[0]["error"]


@pytest.mark.parametrize("text,minimum", [("3–5 years of work experience", 3),
    ("3-5 years of work experience", 3), ("3 to 5 years of work experience", 3),
    ("Minimum 7.5 year(s) of experience is required", 7.5)])
def test_experience_range_lower_bound_and_parenthesized_years_are_grounded(text, minimum):
    from classified_parser import Block, ExtractedPart, ground
    part = ExtractedPart(category="candidate_requirement", source_quote=text,
        priority="required", kind="experience", qualification_any_of=[{"degree": "any", "min_years": minimum}])
    block = Block("C20", text, [20], "Requirements", "required")
    assert ground(part, block).qualification_any_of[0].min_years == minimum
    with pytest.raises(ValueError, match="years are not grounded"):
        ground(part.model_copy(update={"qualification_any_of": [
            part.qualification_any_of[0].model_copy(update={"min_years": minimum + 2})]}), block)


def test_section_heading_cannot_be_used_as_candidate_evidence():
    from classified_parser import Block, ExtractedPart, ground
    quote = "Minimum 7.5 year(s) of experience is required"
    part = ExtractedPart(category="candidate_requirement", source_quote=quote,
        priority="required", kind="experience")
    with pytest.raises(ValueError, match="substring of candidate text, not section"):
        ground(part, Block("C34", "Equal Employment Opportunity Statement", [34], quote, "required"))


def response(text, scores=None):
    from clause_router import _BULLET
    rows = []
    for n, raw in enumerate(text.splitlines(), 1):
        value = _BULLET.sub("", raw.strip()).strip()
        if value:
            rows.append({"line_no": n, "text": value, "score": (scores or {}).get(n, 0.005),
                         "keep": False, "is_heading": 0, "section_heading": "wrong"})
    return {"model": "fixture-model", "lines": rows}


def job(text):
    return SimpleNamespace(job_id="test:1", snapshot_id="snap_2026-11-24", description_text=text)


def test_threshold_is_additive_and_heading_is_context_not_a_requirement():
    text = "Minimum requirements\n- Proficiency in SQL\nExcellent communication skills"
    chosen = select_lines(text, response(text, {1: 0.99, 2: 0.01, 3: 0.001}))
    assert [(r.selected, r.reason) for r in chosen.lines] == [
        (False, "heading_context"), (True, "classifier_threshold"), (False, "discarded")]
    assert chosen.lines[1].section_heading == "Minimum requirements"
    assert chosen.lines[1].raw == "- Proficiency in SQL"
    assert chosen.lines[2].score == 0.001


@pytest.mark.parametrize("text,expected", [
    ("Tools: Python, SQL, Spark", "technical_list"),
    ("Bachelor's degree and 3 years of experience are required.", "explicit_degree_and_years"),
    ("This is a 3 month temporary employment engagement.", "explicit_employment_duration"),
    ("Applicants must have work authorization.", "explicit_work_authorization"),
    ("US citizenship is required.", "explicit_work_authorization"),
    ("Visa sponsorship is not offered.", "explicit_work_authorization"),
    ("Applicants must have a GPA of 3.0.", "explicit_gpa"),
    ("You must be currently enrolled in a master's program.", "explicit_enrollment"),
    ("Graduation must be between December 2026 and June 2027.", "explicit_graduation_window"),
    ("You must work in the Boston office at least 3 days per week.", "explicit_workplace"),
    ("Location: Boston", "explicit_location"),
    ("The start date is July 2027.", "explicit_start_date"),
    ("Strong communication and collaboration skills.", None),
    ("We offer 3 months of parental leave.", None),
    ("Employee benefits include visa advice.", None),
    ("We are an equal opportunity employer regardless of citizenship.", None),
    ("Sponsorship is not guaranteed.", None),
    ("We are committed to an in-office culture.", None),
    ("Build tools: Python, SQL, Spark", None),
    ("Company overview: our customers use Python, SQL, Spark.", None),
    ("Master's degree and 3 years of experience receive higher salary.", None),
    ("No professional work experience required.", None),
])
def test_narrow_rescue(text, expected):
    vocabulary = SkillVocabulary()
    assert rescue_reason(text, vocabulary) == expected
    chosen = select_lines(text, response(text), vocabulary=vocabulary)
    assert chosen.lines[0].selected == bool(expected)


def test_duties_section_cannot_veto_a_model_selected_skill():
    text = "What You'll Do\nProficiency in SQL"
    chosen = select_lines(text, response(text, {2: 0.95}))
    result = parse_selected(job(text), chosen)
    assert result.candidate_requirements[0].skill_groups == [["SQL"]]
    assert result.candidate_requirements[0].priority == "unspecified"


def test_technical_context_does_not_create_a_candidate_gap():
    text = "Technologies & Tools We Use:\nTools: Python, SQL, Spark"
    result = parse_selected(job(text), select_lines(text, response(text)))
    assert not result.candidate_requirements
    assert result.technical_context[0].priority == "unspecified"
    assert result.technical_context[0].skill_groups == [["Python"], ["SQL"], ["Spark"]]


def test_explicit_qualification_heading_is_not_downgraded_to_team_context():
    from classified_parser import local_part
    vocabulary = SkillVocabulary()
    text = "Minimum requirements\nTools: Python, SQL, Spark"
    selected = select_lines(text, response(text), vocabulary=vocabulary)
    candidate = blocks(text, selected)[0]
    assert local_part(candidate, vocabulary) is None  # Structuring LLM receives the required hint.


def test_job_condition_in_benefits_section_survives_without_legacy_filtering():
    text = "Benefits\nApplicants must have work authorization.\nWe offer 3 months of parental leave."
    result = parse_selected(job(text), select_lines(text, response(text)))
    assert not result.candidate_requirements
    assert len(result.job_conditions) == 1
    assert result.job_conditions[0].condition_type == "work_authorization"
    assert result.job_conditions[0].status == "needs_review"


def test_or_paths_remain_one_original_span_and_or_never_becomes_requirement():
    text = "Requirements\nMaster's degree and 2 years\nOR\nBachelor's degree and 3 years"
    chosen = select_lines(text, response(text, {2: 0.99, 3: 0.99, 4: 0.99}))
    result = parse_selected(job(text), chosen)
    assert len(result.candidate_requirements) == 1
    req = result.candidate_requirements[0]
    assert req.line_nos == [2, 3, 4]
    assert req.source_quote in text
    assert [p.model_dump() for p in req.qualification_any_of] == [
        {"degree": "master", "min_years": 2}, {"degree": "bachelor", "min_years": 3}]
    assert not blocks("OR", select_lines("OR", response("OR", {1: 0.99})))


def test_low_scoring_degree_alternative_is_restored_with_its_accepted_neighbor():
    text = "Requirements\nMaster's degree\nOR\nBachelor's degree and 3 years"
    chosen = select_lines(text, response(text, {4: 0.99}))
    assert chosen.lines[1].reason == "qualification_path_context"
    result = parse_selected(job(text), chosen)
    assert len(result.candidate_requirements) == 1
    assert [p.model_dump() for p in result.candidate_requirements[0].qualification_any_of] == [
        {"degree": "master", "min_years": None}, {"degree": "bachelor", "min_years": 3}]


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -0.1, 1.1, True, "0.9"])
def test_invalid_scores_fail_closed(score):
    with pytest.raises(ValueError):
        select_lines("Proficiency in SQL", response("Proficiency in SQL", {1: score}))


@pytest.mark.parametrize("damage", ["missing", "duplicate", "wrong_text", "unknown"])
def test_predictions_must_match_original_source(damage):
    text = "Requirements\nProficiency in SQL"
    r = response(text)
    if damage == "missing":
        r["lines"].pop()
    elif damage == "duplicate":
        r["lines"].append(r["lines"][0])
    elif damage == "wrong_text":
        r["lines"][0]["text"] = "Other text"
    else:
        r["lines"][0]["line_no"] = 100
    with pytest.raises(ValueError):
        select_lines(text, r)


class FakeClient:
    def __init__(self, items):
        self.models = self
        self.items = items
        self.requests = []
    def generate_content(self, **kwargs):
        self.requests.append(kwargs)
        return SimpleNamespace(text=json.dumps({"items": self.items}))


def test_llm_structures_selected_candidate_with_original_heading():
    text = "What You'll Do\nExperience with causal reasoning in financial markets."
    part = {"category": "candidate_requirement", "source_quote": text.splitlines()[1],
            "priority": "unspecified", "kind": "capability", "status": "needs_review"}
    client = FakeClient([{"candidate_id": "C2", "parts": [part]}])
    result = parse_selected(job(text), select_lines(text, response(text, {2: 0.95})), client, model="fake")
    assert result.candidate_requirements[0].parsed_by == "llm"
    assert json.loads(client.requests[0]["contents"])["candidates"][0]["section"] == "What You'll Do"


@pytest.mark.parametrize("items", [[], [{"candidate_id": "C99", "parts": []}],
    [{"candidate_id": "C1", "parts": []}, {"candidate_id": "C1", "parts": []}]])
def test_llm_missing_duplicate_or_unknown_candidates_rejected(items):
    text = "Experience working with unusual data sources."
    with pytest.raises(ValueError):
        parse_selected(job(text), select_lines(text, response(text, {1: 0.9})), FakeClient(items), model="fake")


def test_hallucinated_evidence_is_kept_as_rejected_not_as_a_record():
    text = "Experience working with unusual data sources."
    items = [{"candidate_id": "C1", "parts": [{"category": "candidate_requirement", "source_quote": "Invented skill",
              "priority": "required", "kind": "skill", "skill_groups": [["Invented"]]}]}]
    result = parse_selected(job(text), select_lines(text, response(text, {1: 0.9})), FakeClient(items), model="fake")
    assert result.candidate_requirements == []
    assert [r["code"] for r in result.rejected_parts] == ["quote_not_found"]


def test_stale_selection_is_rejected_before_extraction():
    text = "Proficiency in SQL"
    with pytest.raises(ValueError, match="different original JD"):
        parse_selected(job(text + "!"), select_lines(text, response(text, {1: 0.9})))


def test_format_repair_is_bounded_and_does_not_duplicate_partial_items():
    text = "Experience with unusual data sources.\nExperience with novel analysis methods."
    def part(quote):
        return {"category": "candidate_requirement", "source_quote": quote,
            "priority": "unspecified", "kind": "capability"}
    class RepairClient:
        def __init__(self):
            self.models = self
            self.calls = 0
        def generate_content(self, **kwargs):
            self.calls += 1
            items = [{"candidate_id": "C1", "parts": [part(text.splitlines()[0])]}]
            if self.calls > 1:
                items.append({"candidate_id": "C2", "parts": [part(text.splitlines()[1]) ]})
            return SimpleNamespace(text=json.dumps({"items": items}))
    client = RepairClient()
    result = parse_selected(job(text), select_lines(text, response(text, {1: 0.9, 2: 0.9})), client, model="fake")
    assert client.calls == 2
    assert len(result.candidate_requirements) == 2


def test_candidate_without_priority_is_not_promoted_to_required():
    text = "Proficiency in SQL"
    result = parse_selected(job(text), select_lines(text, response(text, {1: 0.9})))
    assert result.candidate_requirements[0].priority == "unspecified"


def test_fixed_36_job_benchmark_is_reproducible():
    from evaluate_selection import evaluate
    report = evaluate(Path(__file__).parent / "fixtures/model3_test_scores.json")
    assert (report["jobs"], report["lines"]) == (36, 1441)
    metrics = report["metrics"]
    assert (metrics["native_keep"]["tp"], metrics["native_keep"]["fp"]) == (305, 19)
    assert (metrics["score_001_rescue"]["tp"], metrics["score_001_rescue"]["fp"],
            metrics["score_001_rescue"]["fn"]) == (325, 76, 6)


def test_cli_selection_only_does_not_need_model_credentials(tmp_path):
    import subprocess
    text = "Requirements\nProficiency in SQL"
    input_path, scores, output = [tmp_path / name for name in ("job.json", "scores.json", "result.json")]
    input_path.write_text(json.dumps(vars(job(text))), encoding="utf-8")
    scores.write_text(json.dumps(response(text, {2: 0.99})), encoding="utf-8")
    command = [sys.executable, str(ROOT / "src/jd-parser/parse_classified.py"),
        "--input", str(input_path), "--predictions", str(scores), "--output", str(output), "--selection-only"]
    subprocess.run(command, check=True, capture_output=True)
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["selection"]["lines"][1]["selected"]
    again = subprocess.run(command, capture_output=True)
    assert again.returncode != 0  # No overwriting earlier review artifacts.


@pytest.mark.parametrize("text,degree", [("Bachelors or Masters degree in CS", "master"),
    ("Currently enrolled in an MBA program", "master"), ("Advanced degree in Statistics", "master"),
    ("BEng/MEng in engineering", "bachelor"), ("Undergraduate degree in Economics", "bachelor")])
def test_real_degree_spellings_are_grounded(text, degree):
    from classified_parser import Block, ExtractedPart, ground
    part = ExtractedPart(category="candidate_requirement", source_quote=text, priority="required",
        kind="education", qualification_any_of=[{"degree": degree, "min_years": None}])
    ground(part, Block("C1", text, [1], "Requirements", "required"))


def test_word_years_ground_and_upper_bounds_need_review():
    from classified_parser import Block, ExtractedPart, ground
    text = "A minimum of two years of relevant experience"
    part = ExtractedPart(category="candidate_requirement", source_quote=text, priority="required",
        kind="experience", qualification_any_of=[{"degree": "any", "min_years": 2}], status="resolved")
    assert ground(part, Block("C1", text, [1], "Q", "required")).status == "resolved"
    capped = "up to two years of experience"
    part = part.model_copy(update={"source_quote": capped})
    assert ground(part, Block("C1", capped, [1], "Q", "required")).status == "needs_review"


def test_rich_experience_clause_stays_resolved():
    from classified_parser import Block, ExtractedPart, ground
    text = "5+ years of experience building production ML systems"
    part = ExtractedPart(category="candidate_requirement", source_quote=text, priority="required",
        kind="experience", qualification_any_of=[{"degree": "any", "min_years": 5}], status="resolved")
    assert ground(part, Block("C1", text, [1], "Q", "required")).status == "resolved"


def test_grounding_failure_gets_one_repair_then_keeps_valid_parts():
    text = "Experience with unusual data sources.\nExperience with novel analysis methods."
    good = {"category": "candidate_requirement", "source_quote": "Experience with novel analysis methods.",
            "priority": "unspecified", "kind": "capability"}
    bad = {"category": "candidate_requirement", "source_quote": "Experience with unusual & rare data",
           "priority": "unspecified", "kind": "capability"}

    class Client:
        def __init__(self):
            self.calls = 0
            self.models = self

        def generate_content(self, **_):
            self.calls += 1
            return SimpleNamespace(text=json.dumps({"items": [{"candidate_id": "C1", "parts": [bad]},
                                                              {"candidate_id": "C2", "parts": [good]}]}))
    client = Client()
    result = parse_selected(job(text), select_lines(text, response(text, {1: 0.9, 2: 0.9})), client, model="fake")
    assert client.calls == 2
    assert [r.source_quote for r in result.candidate_requirements] == ["Experience with novel analysis methods."]
    assert [r["code"] for r in result.rejected_parts] == ["quote_not_found"]
