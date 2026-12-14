"""Offline tests for the recommender (no LLM). Run from src/recommender:  uv run --extra dev pytest -q"""

import copy
import json
import sys
from datetime import date
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import recommender as R  # noqa: E402
import match as M  # noqa: E402  (src/matcher, put on sys.path by recommender)

AS_OF = date(2026, 10, 15)
NORM = M.Normalizer()
PROFILES = {p.stem: json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((R.REPO / "src" / "matcher" / "tests" / "profiles").glob("*.json"))}
JOBS = {p.stem: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((R.REPO / "data" / "labels" / "jd_requirements").glob("*.json"))}


def make_judge(missing_words=()):
    """Fake LLM judge: 'insufficient' if the requirement text contains one of missing_words,
    otherwise 'supported' with the resume's first bullet."""
    import re

    def judge(messages, model):
        text = messages[1]["content"]
        reqs = re.findall(r"^(R\d+): (.*)$", text.split("Resume evidence:")[0], re.M)
        first = re.search(r"^((?:E|P)\d+\.\d+):", text.split("Resume evidence:")[1], re.M).group(1)
        out = []
        for rid, quote in reqs:
            miss = any(w.lower() in quote.lower() for w in missing_words)
            out.append({"requirement_id": rid, "status": "insufficient" if miss else "supported",
                        "evidence_ids": [] if miss else [first], "reason": "fake"})
        return {"judgments": out}
    return judge


def run(resume, job, judge=M.offline_judge):
    m, _ = M.match_one(PROFILES[resume], JOBS[job], normalizer=NORM, as_of=AS_OF, judge_call=judge, model="m")
    return m


def notes_for(resume, job, judge=M.offline_judge):
    return R.job_notes(run(resume, job, judge), JOBS[job], PROFILES[resume])


# ---------------------------------------------------------------- input checks

def test_inputs_must_belong_together():
    m = run("07_messy_format", "mercor_de")
    assert R.check_inputs(m, JOBS["mercor_de"], PROFILES["07_messy_format"]) == []
    assert any("job" in p for p in R.check_inputs(m, JOBS["lyft_de_intern"], PROFILES["07_messy_format"]))
    assert any("resume" in p for p in R.check_inputs(m, JOBS["mercor_de"], PROFILES["01_wrapped_bullets"]))
    bad = copy.deepcopy(m)
    bad["results"][1]["evidence_ids"] = ["E9.9"]
    assert any("E9.9" in p for p in R.check_inputs(bad, JOBS["mercor_de"], PROFILES["07_messy_format"]))


# ---------------------------------------------------------------- note types

def test_missing_required_skill_is_build():
    notes = notes_for("13_cs_undergrad", "mercor_de")
    build = [n for n in notes if n["type"] == "build"]
    assert build and "R4" in build[0]["cites"] and "Fivetran or dbt or Snowflake: missing" in build[0]["text"]


def test_one_jd_line_gives_one_note_with_a_bullet_citation():
    notes = notes_for("07_messy_format", "mercor_de")
    line = [n for n in notes if "R2" in n["cites"]]
    assert len(line) == 1                                                # R1-R4 share one JD sentence
    n = line[0]
    # Python is only in the Skills section: a gap to build (docs/MATCHING_POLICY.md), so the line is "build"
    assert n["type"] == "build" and {"R1", "R2", "R3", "R4", "E2.1", "E1.2"} <= set(n["cites"])
    assert "wrote ad-hoc SQL for finance" not in n["text"]              # shown once via E2.1 in the disclosure
    assert "scale or a result" in n["text"]
    assert "Python is only in your skills list, no bullet shows it" in n["text"]
    assert "dbt ✓ (E1.2)" in n["text"]                                  # names the alternative actually used
    assert n["text"].startswith("Proven experience in data engineering, with strong knowledge of SQL, Python, and…")


def test_eligibility_notes_come_first():
    # Wrong degree level is still ruled on (enrollment and graduation timing are only "please confirm").
    notes = notes_for("13_cs_undergrad", "pinterest_ms_ds_intern")
    assert notes[0]["text"].startswith("Not eligible")
    # A blocker is the only note: conditions to confirm and gap advice are moot for this job.
    assert len(notes) == 1


def test_open_conditions_merge_into_one_quoted_note_and_judge_failures_are_not_quoted():
    from judge import NO_JUDGMENT
    jd = {"requirements": [{"id": rid, "priority": p, "source_quote": q} for rid, p, q in [
        ("R1", "eligibility", "Location: Toronto"), ("R2", "eligibility", "Available summer 2027"),
        ("R3", "eligibility", "Location: Toronto"), ("R4", "required", "Hiring process notice")]]}
    gate = {"priority": "eligibility", "method": "rule", "status": "unknown", "evidence_ids": []}
    match = {"results": [{**gate, "requirement_id": "R1", "reason": '"Location: Toronto"'},
                         {**gate, "requirement_id": "R2", "reason": '"Available summer 2027"'},
                         {**gate, "requirement_id": "R3", "reason": '"Location: Toronto"'},      # same line twice
                         {"requirement_id": "R4", "priority": "required", "method": "llm", "status": "uncertain",
                          "evidence_ids": [], "reason": NO_JUDGMENT}]}
    notes = R.job_notes(match, jd, {"evidence": [], "experience": [], "education": []})
    assert [n["text"] for n in notes] == ['Please confirm — "Location: Toronto"; "Available summer 2027".',
                                          "1 requirement could not be checked automatically; read it in the posting."]


def test_a_question_is_not_a_condition_to_confirm():
    # Seen live: 'Please confirm — "Candidates must live in the United States"; "Not based in Denver?"'.
    jd = {"requirements": [{"id": rid, "priority": "eligibility", "source_quote": q} for rid, q in [
        ("R1", "Candidates must live in the United States"), ("R2", "Not based in Denver?")]]}
    gate = {"priority": "eligibility", "method": "rule", "status": "unknown", "evidence_ids": []}
    match = {"results": [{**gate, "requirement_id": "R1", "reason": '"Candidates must live in the United States"'},
                         {**gate, "requirement_id": "R2", "reason": '"Not based in Denver?"'}]}
    notes = R.job_notes(match, jd, {"evidence": [], "experience": [], "education": []})
    assert [n["text"] for n in notes] == ['Please confirm — "Candidates must live in the United States".']


def test_llm_partial_and_soft_skill_notes():
    def judge(messages, model):
        return {"judgments": [{"requirement_id": rid, "status": st, "evidence_ids": ev, "reason": "why"}
                              for rid, st, ev in [("R1", "supported", ["E1.1"]), ("R5", "partial", ["E1.1"]),
                                                  ("R6", "supported", ["E1.2"]), ("R7", "partial", ["E1.3"]),
                                                  ("R8", "insufficient", []), ("R9", "partial", [])]]}
    notes = notes_for("07_messy_format", "mercor_de", judge)
    texts = {n["cites"][0]: n for n in notes}
    assert texts["R5"]["type"] == "reframe" and "E1.1" in texts["R5"]["cites"]
    assert '"migrated nightly ETL' in texts["R5"]["text"]
    assert texts["R8"]["type"] == "review" and texts["R8"]["text"].startswith("Soft skill")   # soft never "build"
    # R9 partial without evidence -> uncertain by the judge checks -> review
    assert texts["R9"]["type"] == "review"


def test_required_before_preferred():
    notes = notes_for("07_messy_format", "stripe_data_analyst")
    keys = [n["_key"] for n in notes]
    assert keys == sorted(keys)
    pref = [i for i, n in enumerate(notes) if "(nice to have)" in n["text"]]
    assert pref and all("(nice to have)" not in n["text"] for n in notes[:pref[0]])


# ---------------------------------------------------------------- report

def pairs_for(resume, judge=M.offline_judge):
    return [(run(resume, j, judge), JOBS[j]) for j in JOBS]


def test_report_caps_notes_and_counts_the_rest():
    profile, pairs = PROFILES["07_messy_format"], pairs_for("07_messy_format")
    report, problems = R.build_report(profile, pairs, max_notes=2)
    assert problems == []
    full, _ = R.build_report(profile, pairs, max_notes=100)
    for job, all_notes in zip(report["jobs"], full["jobs"]):
        assert len(job["notes"]) <= 2
        assert job["more_notes"] == len(job["additional_notes"])
        assert job["notes"] + job["additional_notes"] == all_notes["notes"]
    extra = next(j["additional_notes"] for j in report["jobs"] if j["more_notes"] > 0)
    extra[0]["cites"].append("P123.45")
    assert any("P123.45" in error for error in R.validate_report(report, pairs, profile))


def test_ineligible_jobs_rank_last():
    report, _ = R.build_report(PROFILES["09_ms_stats_student"], pairs_for("09_ms_stats_student"))
    elig = [j["eligibility"] for j in report["jobs"]]
    first_not_met = elig.index("not_met")
    assert all(e == "not_met" for e in elig[first_not_met:])
    assert [j["rank"] for j in report["jobs"]] == list(range(1, len(elig) + 1))


def jobs_of(item):
    return {j["job_id"] for j in item["jobs"]}


def test_show_on_resume_vs_to_build():
    # A skill not found by name now goes to the LLM too; this fake LLM finds no Spark (07 has none).
    report, problems = R.build_report(PROFILES["07_messy_format"], pairs_for("07_messy_format", make_judge(["Spark"])))
    assert problems == []
    show = {g["skill"]: g for g in report["show_on_resume"]}
    build = {g["name"]: g for g in report["to_build"]}
    # Python is in 07's skills list but no bullet uses it -> a resume fix, not something to learn
    assert "python" in show and "python" not in build
    # old:43303 asks for a current master's; 07 has graduated, which is now "please confirm", so it is in reach.
    assert jobs_of(show["python"]) == {"old:4569", "old:9746", "old:43303", "src:1787486aa4792c7cab27"}
    # Spark is nowhere -> to build; "Spark or Hadoop" (Stripe DS) is folded into Spark.
    # Names are spelled as the resume lists them ("python"), else as the posting does ("Spark").
    assert not {"spark or hadoop", "Spark or Hadoop", "spark"} & set(build) and build["Spark"]["kind"] == "skill"
    assert jobs_of(build["Spark"]) == {"old:9746", "src:1787486aa4792c7cab27"}
    # Lyft and Pinterest ask for current enrollment; 07 has graduated. That is "please confirm", not a ruling,
    # so they stay in reach (Dec 2026 policy). Jobs ruled out are covered by test_not_eligible_jobs_are_out_of_reach.
    assert {"old:16873", "old:43303"} <= set(report["jobs_within_reach"])
    for item in report["show_on_resume"] + report["to_build"]:
        assert jobs_of(item) <= set(report["jobs_within_reach"])


def test_skills_named_in_a_free_text_line_fill_the_lists():
    # Mercor R1 has no skills_any_of: "... strong knowledge of SQL, Python, and modern data stack tools
    # (Fivetran, dbt, Snowflake ...)". The LLM judges it. When it is not supported, the skills are read from its text.
    name, where = "07_messy_format", {"job_id": "old:4569", "requirement_id": "R1", "priority": "required"}
    report, problems = R.build_report(PROFILES[name], pairs_for(name, make_judge(["modern data stack"])))
    assert problems == []
    show = {g["skill"]: g for g in report["show_on_resume"]}
    build = {g["name"]: g for g in report["to_build"]}
    assert where not in show.get("python", {"jobs": []})["jobs"]        # only in Skills is a gap, not a fix
    assert where in build["python"]["jobs"]
    assert build["Fivetran"] == {"name": "Fivetran", "kind": "skill", "jobs": [where]}    # nowhere -> learn it
    assert not {"sql", "dbt", "snowflake"} & {n.lower() for n in build}  # a bullet already uses these
    assert not any(n.startswith("Proven experience") for n in build)     # the skill stands for the sentence
    # the same line, found supported, adds nothing
    base, _ = R.build_report(PROFILES[name], pairs_for(name, make_judge()))
    assert where not in next(g for g in base["show_on_resume"] if g["skill"] == "python")["jobs"]
    assert "Fivetran" not in {g["name"] for g in base["to_build"]}
    # a field of work is not a skill to list: Mercor R9 names "machine learning" only
    fields, _ = R.build_report(PROFILES[name], pairs_for(name, make_judge(["machine learning workflows"])))
    assert "machine learning" not in {g["name"].lower() for g in fields["to_build"]}


def test_action_rule_gives_the_saved_action_for_every_fixture():
    # mark_if_closed applies the matcher's policy again; with nothing closed it must agree with the matcher
    for name in PROFILES:
        for judge in (M.offline_judge, make_judge(), make_judge(["experience"])):
            for match, jd in pairs_for(name, judge):
                assert R.action_if(match, jd) == match["recommendation"]["action"]


def test_gap_entry_says_what_closing_it_would_change():
    # Hand-made results, so the test does not depend on which skills the alias table knows.
    jd = {"job_id": "j", "requirements": [{"id": rid, "priority": "required", "source_quote": quote} for rid, quote in
                                          (("R1", "Build data pipelines"), ("R2", "Design dashboards"))]}

    def match(action, r1, r2):
        return {"job_id": "j", "recommendation": {"action": action}, "results": [
            {"requirement_id": rid, "priority": "required", "method": "llm", "status": status,
             "evidence_ids": ["E1.1"] if status in {"supported", "partial"} else [], "evidence_type": "none"}
            for rid, status in (("R1", r1), ("R2", r2))]}

    def marked(saved, whole=(("j", "R1"),)):
        items = [{"name": "pipelines", "kind": "capability",
                  "jobs": [{"job_id": "j", "requirement_id": "R1", "priority": "required"}]}]
        R.mark_if_closed(items, [(saved, jd)], set(whole))
        return items[0]["jobs"][0].get("if_closed")

    assert marked(match("build", "insufficient", "supported")) == "apply"      # the only required gap
    assert marked(match("build", "insufficient", "partial")) == "reframe"      # the rest is partly shown
    assert marked(match("build", "insufficient", "uncertain")) == "apply"      # uncertain rows are not scored
    assert marked(match("build", "insufficient", "insufficient")) is None      # another gap: no change
    # A skill read from the text of a longer line is not the whole requirement: nothing is claimed
    # (the Fivetran entry in test_skills_named_in_a_free_text_line_fill_the_lists has no "if_closed").
    assert marked(match("build", "insufficient", "supported"), whole=()) is None
    # Nothing is claimed when the rule and the saved action disagree.
    assert marked(match("needs_review", "insufficient", "supported")) is None


def test_only_capability_lines_are_marked_in_a_report():
    # A named skill gets no claim: one bullet may not satisfy a line that asks for depth or years,
    # and a skill read from a longer line may not satisfy that line.
    for name in PROFILES:
        for judge in (make_judge(), make_judge(["experience"]), make_judge(["dashboards"])):
            report, problems = R.build_report(PROFILES[name], pairs_for(name, judge))
            assert problems == []                                              # the schema accepts the new field
            action = {job["job_id"]: job["action"] for job in report["jobs"]}
            assert not any("if_closed" in entry for item in report["show_on_resume"] for entry in item["jobs"])
            for item in report["to_build"]:
                for entry in item["jobs"]:
                    if "if_closed" in entry:
                        assert item["kind"] == "capability" and entry["if_closed"] != action[entry["job_id"]]


def test_capability_gap_in_a_report_says_what_closing_it_would_change():
    # Made from the fixtures without naming a requirement, so it does not depend on the alias table:
    # take a required capability line the fake judge found supported, and call it "insufficient".
    for name, profile in PROFILES.items():
        idx = R.SkillIndex(profile, NORM)
        for match, jd in pairs_for(name, make_judge()):
            before = match["recommendation"]["action"]
            quotes = {q["id"]: q for q in jd["requirements"]}
            for result in match["results"]:
                q = quotes[result["requirement_id"]]
                if not (result["method"] == "llm" and result["priority"] == "required" and before != "build"
                        and result["status"] == "supported" and q["kind"] == "capability"
                        and not R.is_soft(q["source_quote"]) and not R.named_in(q["source_quote"], idx)):
                    continue
                changed = copy.deepcopy(match)
                gap_result = next(r for r in changed["results"] if r["requirement_id"] == result["requirement_id"])
                gap_result.update(status="insufficient", evidence_ids=[], evidence_type="none")
                changed["recommendation"]["action"] = R.action_if(changed, jd)
                if changed["recommendation"]["action"] != "build" or not R.within_reach(changed, jd):
                    continue
                _, build = R.cross_job_gaps([(changed, jd)], NORM, profile)
                gap = next(g for g in build if any(j["requirement_id"] == result["requirement_id"] for j in g["jobs"]))
                assert gap["kind"] == "capability"
                assert {j["if_closed"] for j in gap["jobs"]} == {before}       # closing it gives the action back
                return
    raise AssertionError("no capability line in the fixtures to test with")


def test_report_is_built_when_the_what_if_step_fails(monkeypatch):
    monkeypatch.setattr(R, "mark_if_closed", lambda *args: 1 / 0)
    report, problems = R.build_report(PROFILES["07_messy_format"], pairs_for("07_messy_format", make_judge(["Spark"])))
    assert problems == [] and report["to_build"]
    assert not any("if_closed" in j for g in report["to_build"] for j in g["jobs"])


def test_jobs_out_of_reach_do_not_fill_the_lists():
    name = "09_ms_stats_student"
    pairs = pairs_for(name, make_judge(["Spark", "dashboards", "SQL"]))
    report, problems = R.build_report(PROFILES[name], pairs)
    assert problems == []
    scores = {m["job_id"]: R.job_score(m, jd) for m, jd in pairs}
    reach = set(report["jobs_within_reach"])
    assert reach == {j for j, sc in scores.items() if sc is not None and sc >= R.MIN_REACH} - {
        m["job_id"] for m, _ in pairs if m["summary"]["eligibility"] == "not_met"}
    for item in report["show_on_resume"] + report["to_build"]:
        assert {j["job_id"] for j in item["jobs"]} <= reach


def test_capability_gaps_merge_identical_jd_text_and_skip_soft_skills():
    judge = make_judge(["AI tools", "communicat", "PhD or MSc"])
    report, problems = R.build_report(PROFILES["10_senior_data_analyst"], pairs_for("10_senior_data_analyst", judge))
    assert problems == []
    caps = {g["name"]: g for g in report["to_build"] if g["kind"] == "capability"}
    # aliases v0.6 knows "AI tools", so the line is a named skill gap rather than a capability sentence;
    # the same requirement in Stripe DS (required) and Stripe DA (preferred) still becomes one gap
    ai = next(g for g in report["to_build"] if g["name"] == "AI tools")
    assert {(j["job_id"], j["priority"]) for j in ai["jobs"]} == {("old:9746", "required"),
                                                                   ("src:1787486aa4792c7cab27", "preferred")}
    assert not any("communicat" in n.lower() for n in caps)              # soft skills are never "to build"
    assert not any(n.startswith("A PhD or MSc") for n in caps)            # nor degrees
    req_counts = [len({j["job_id"] for j in g["jobs"] if j["priority"] == "required"}) for g in report["to_build"]]
    assert req_counts == sorted(req_counts, reverse=True)                 # most required first


def test_shared_line_capability_says_what_it_excludes():
    judge = make_judge(["data modeling"])
    # Graduating inside Lyft's Dec 2027 - Summer 2028 window keeps the job within reach.
    profile = copy.deepcopy(PROFILES["09_ms_stats_student"])
    profile["education"][0]["end_date"] = "May 2028"
    pairs = [(M.match_one(profile, JOBS[j], normalizer=NORM, as_of=AS_OF, judge_call=judge, model="m")[0], JOBS[j])
             for j in JOBS]
    report, _ = R.build_report(profile, pairs)
    names = [g["name"] for g in report["to_build"]]
    # Lyft R5 shares its line with R4 (SQL, supported for 09): the gap must not read as "SQL missing".
    # With aliases v0.6 "data modeling" is a named skill, so the gap is named directly.
    assert "data modeling" in names
    assert not any(name.strip().lower() == "sql" for name in names)


@pytest.mark.parametrize("status", ["supported", "partial"])
def test_pipeline_evidence_survives_missing_optimization_in_the_same_sentence(status):
    profile = PROFILES["07_messy_format"]  # E1.1 describes a nightly ETL job without using "data pipelines".
    row = {"kind": "skill", "section": "Qualifications", "status": "resolved", "priority": "preferred",
           "parsed_by": "rule", "qualification_any_of": None,
           "source_quote": "Support the design and optimization of data pipelines."}
    jd = {"job_id": "mixed", "snapshot_id": "snap_2026-12-14", "parser_version": "t", "requirements": [
        {**row, "id": "R1", "priority": "required", "source_quote": "SQL", "skills_any_of": [{"raw": "SQL"}]},
        {**row, "id": "R13", "skills_any_of": [{"raw": "Data Pipelines"}]},
        {**row, "id": "R14", "skills_any_of": [{"raw": "optimization"}]},
        {**row, "id": "R16", "kind": "capability", "skills_any_of": []}]}

    def judge(messages, model):
        return {"judgments": [{"requirement_id": "R13", "status": status, "evidence_ids": ["E1.1"],
                               "reason": "Nightly ETL shows pipeline work."},
                              *[{"requirement_id": rid, "status": "insufficient", "evidence_ids": [],
                                 "reason": "No optimization shown."} for rid in ["R14", "R16"]]]}

    match, _ = M.match_one(profile, jd, normalizer=NORM, as_of=AS_OF, judge_call=judge, model="m")
    report, problems = R.build_report(profile, [(match, jd)])
    assert problems == []
    assert [g["name"] for g in report["to_build"]] == ["optimization"]
    assert [g["skill"] for g in report["show_on_resume"]] == (["Data Pipelines"] if status == "supported" else [])
    assert "E1.1" in report["jobs"][0]["notes"][0]["cites"]


def test_coverage_ignores_soft_skills():
    from judge import is_soft
    m, jd = run("07_messy_format", "stripe_data_analyst"), JOBS["stripe_data_analyst"]
    quote = {q["id"]: q["source_quote"] for q in jd["requirements"]}
    soft = {r["requirement_id"] for r in m["results"] if r["priority"] == "required" and is_soft(quote[r["requirement_id"]])}
    assert soft == {"R3", "R4", "R6"}                    # attention to detail, communication, collaboration
    hard = [r for r in m["results"] if r["priority"] == "required" and r["requirement_id"] not in soft]
    expected = round(sum(1 if r["status"] == "supported" else .5 if r["status"] == "partial" else 0 for r in hard) / len(hard), 2)
    assert R.required_coverage(m, jd) == expected


def test_citations_are_the_supported_requirements_that_cite_a_bullet():
    resume = {"evidence": [{"id": "E1.1", "source_text": "Built dashboards in Tableau."},
                           {"id": "P1.1", "source_text": "Trained a model."}]}
    quotes = ["Experience with Tableau", "Strong communication skills", "A degree in statistics",
              "Experience with Spark", "Python"]
    jd = {"requirements": [{"id": f"R{i}", "source_quote": quote} for i, quote in enumerate(quotes, 1)]}

    def result(rid, status, ids, priority="required"):
        return {"requirement_id": rid, "priority": priority, "status": status, "evidence_ids": ids}

    match = {"job_id": "j1", "results": [
        result("R1", "supported", ["E1.1", "P1.1"], "preferred"),   # cited, with both bullets
        result("R2", "supported", ["E1.1"]),                        # a soft skill: left out
        result("R3", "supported", ["ED1"]),                         # an education record, not a bullet
        result("R4", "partial", ["P1.1"]),                          # not fully met
        result("R5", "insufficient", [])]}
    lines, citations = R.cited_lines(resume, [(match, jd)])
    assert lines == [{"id": "E1.1", "text": "Built dashboards in Tableau."}, {"id": "P1.1", "text": "Trained a model."}]
    assert citations == [{"job_id": "j1", "requirement_id": "R1", "priority": "preferred",
                          "quote": "Experience with Tableau", "evidence_ids": ["E1.1", "P1.1"]}]


def test_report_lists_every_bullet_and_cites_only_real_ones():
    name = "07_messy_format"
    pairs = pairs_for(name, make_judge(["dashboards"]))
    report, problems = R.build_report(PROFILES[name], pairs)
    assert problems == []                                   # the report schema accepts the two new lists
    assert [line["id"] for line in report["resume_lines"]] == [e["id"] for e in PROFILES[name]["evidence"]]
    ids = {line["id"] for line in report["resume_lines"]}
    assert report["citations"] and all(c["evidence_ids"] and set(c["evidence_ids"]) <= ids for c in report["citations"])
    methods = {(m["job_id"], r["requirement_id"]): r["method"] for m, _ in pairs for r in m["results"]}
    cited_by = {methods[c["job_id"], c["requirement_id"]] for c in report["citations"]}
    assert {"alias", "llm"} <= cited_by                     # the skill table and the judge both cite bullets


def test_validate_report_catches_wrong_note_types_and_ids():
    pairs = pairs_for("07_messy_format", make_judge(["dashboards"]))
    report, _ = R.build_report(PROFILES["07_messy_format"], pairs)
    bad = copy.deepcopy(report)
    bad["show_on_resume"][0]["jobs"][0]["requirement_id"] = "R1"      # R1 is not a listed-only skill
    job = next(j for j in bad["jobs"] if any(n["type"] == "reframe" for n in j["notes"]))
    note = next(n for n in job["notes"] if n["type"] == "reframe")
    note["type"] = "build"                       # no cited requirement is insufficient -> wrong type
    note["cites"].append("E7.7")                 # invented id
    problems = " ".join(R.validate_report(bad, pairs, PROFILES["07_messy_format"]))
    assert "fits a build note" in problems and "E7.7" in problems and "wrongly points at" in problems


def test_all_fixture_reports_pass_checks():
    for name in PROFILES:
        report, problems = R.build_report(PROFILES[name], pairs_for(name))
        assert problems == [], (name, problems)
        assert len(report["jobs"]) == len(JOBS)


def test_not_eligible_jobs_are_out_of_reach():
    name = "13_cs_undergrad"                     # wrong degree level for Pinterest; 3 full-time years elsewhere
    report, problems = R.build_report(PROFILES[name], pairs_for(name, make_judge(["Spark"])))
    assert problems == []
    assert not set(report["jobs_within_reach"]) & {"old:43303", "old:9746", "src:1787486aa4792c7cab27"}
    for item in report["show_on_resume"] + report["to_build"]:
        assert jobs_of(item) <= set(report["jobs_within_reach"])


def _duty_jd(with_required):
    reqs = [{"id": "R2", "priority": "preferred", "kind": "capability", "status": "resolved", "section": "What you'll do",
             "source_quote": "Build forecasting models for marketplace demand", "skills_any_of": [],
             "qualification_any_of": None, "parsed_by": "llm"}]
    if with_required:
        reqs.insert(0, {"id": "R1", "priority": "required", "kind": "capability", "status": "resolved",
                        "section": "Requirements", "source_quote": "Strong statistics background",
                        "skills_any_of": [], "qualification_any_of": None, "parsed_by": "llm"})
    return {"job_id": "dj", "snapshot_id": "snap_2026-12-11", "parser_version": "t", "requirements": reqs}


@pytest.mark.parametrize("with_required", [True, False])
def test_duties_count_only_when_nothing_is_required(with_required):
    jd, prof = _duty_jd(with_required), PROFILES["07_messy_format"]
    m, _ = M.match_one(prof, jd, normalizer=NORM, as_of=AS_OF, judge_call=make_judge(["forecasting"]), model="m")
    notes = R.job_notes(m, jd, prof)
    duty_notes = [n for n in notes if "R2" in n["cites"]]
    if with_required:                    # a duty is what the job does: no note, no coverage, no "to build"
        assert duty_notes == [] and R.required_coverage(m, jd) == 1.0
    else:                                # nothing required: the duty is the measure
        assert any(n["type"] == "build" and "nice to have" not in n["text"] for n in duty_notes)
        assert R.required_coverage(m, jd) == 0.0


@pytest.mark.parametrize("missing", [[], ["forecasting"]])
def test_a_duty_only_posting_passes_the_report_checks(missing):
    """Regression (Dec 12 run): every duty supported must still give a valid report."""
    jd, prof = _duty_jd(False), PROFILES["07_messy_format"]
    m, _ = M.match_one(prof, jd, normalizer=NORM, as_of=AS_OF, judge_call=make_judge(missing), model="m")
    report, problems = R.build_report(prof, [(m, jd)])
    assert problems == []
    assert report["jobs"][0]["required_coverage"] == (0.0 if missing else 1.0)


def test_work_under_another_name_is_a_keyword_fix_and_skills_only_is_a_gap():
    prof = {"resume_id": "dl", "extractor_version": "t", "education": [],
            "experience": [{"id": "E2", "title": "ML Intern", "organization": "X", "employment_type": "internship",
                            "start_date": "Jun 2026", "end_date": "Aug 2026", "stated_duration_years": None,
                            "source_text": "ML Intern, X"}],
            "evidence": [{"id": "E2.1", "section": "experience", "parent_id": "E2", "source_ref": "",
                          "source_text": "Built a YOLOv8 image classification pipeline", "skills": [{"raw": "YOLOv8"}]}],
            "skills_listed": [{"raw": "Deep Learning"}, {"raw": "Git"}]}
    row = {"kind": "skill", "status": "resolved", "section": "Requirements", "qualification_any_of": None,
           "parsed_by": "llm", "priority": "required"}
    jd = {"job_id": "dl", "snapshot_id": "snap_2026-12-11", "parser_version": "t", "requirements": [
        {**row, "id": "R1", "source_quote": "Trained a deep learning model", "skills_any_of": [{"raw": "Deep Learning"}]},
        {**row, "id": "R2", "source_quote": "Familiarity with Git", "skills_any_of": [{"raw": "Git"}]}]}

    def call(messages, model):
        return {"judgments": [{"requirement_id": "R1", "status": "supported", "evidence_ids": ["E2.1"],
                               "reason": "YOLOv8 is a deep learning model."},
                              {"requirement_id": "R2", "status": "insufficient", "evidence_ids": [],
                               "reason": "Git is listed in Skills, but no bullet shows it."}]}
    m, _ = M.match_one(prof, jd, normalizer=NORM, as_of=AS_OF, judge_call=call, model="m")
    notes = R.job_notes(m, jd, prof)
    assert any(n["type"] == "reframe" and 'use the word "Deep Learning"' in n["text"] for n in notes)
    assert any(n["type"] == "build" and "Git is only in your skills list" in n["text"] for n in notes)
    report, problems = R.build_report(prof, [(m, jd)])
    assert problems == []
    assert [g["skill"] for g in report["show_on_resume"]] == ["Deep Learning"]
    assert [g["name"] for g in report["to_build"]] == ["Git"]
    assert report["jobs"][0]["action"] == "reframe"                # one Skills-only gap; score 0.625
    assert report["jobs"][0]["match_score"] == round((1.0 + 0.25) / 2, 3)


def test_use_the_word_names_one_word_and_never_one_the_bullet_already_has():
    """Seen on the Dec 13 site: 'use the word "ETL or ELT or Apache Airflow"', and 'use the word
    "deploy"' for a bullet that already says 'deployed'."""
    prof = {"resume_id": "w", "extractor_version": "t", "education": [],
            "experience": [{"id": "E2", "title": "ML Intern", "organization": "X", "employment_type": "internship",
                            "start_date": "Jun 2026", "end_date": "Aug 2026", "stated_duration_years": None,
                            "source_text": "ML Intern, X"}],
            "evidence": [
                {"id": "E2.1", "section": "experience", "parent_id": "E2", "source_ref": "",
                 "source_text": "Fine-tuned a ResNet-50 in PyTorch; deployed it with TorchServe",
                 "skills": [{"raw": "PyTorch"}]},
                {"id": "E2.2", "section": "experience", "parent_id": "E2", "source_ref": "",
                 "source_text": "Loaded scraped postings into PostgreSQL every night", "skills": [{"raw": "PostgreSQL"}]}],
            "skills_listed": []}
    row = {"kind": "skill", "status": "resolved", "section": "Requirements", "qualification_any_of": None,
           "parsed_by": "llm", "priority": "required"}
    jd = {"job_id": "w", "snapshot_id": "snap_2026-12-13", "parser_version": "t", "requirements": [
        {**row, "id": "R1", "source_quote": "Deploy and monitor models", "skills_any_of": [{"raw": "deploy"}]},
        {**row, "id": "R2", "source_quote": "Build ETL pipelines",
         "skills_any_of": [{"raw": "ETL"}, {"raw": "ELT"}, {"raw": "Apache Airflow"}]}]}

    def call(messages, model):
        return {"judgments": [{"requirement_id": "R1", "status": "supported", "evidence_ids": ["E2.1"],
                               "reason": "Deployed a model with TorchServe."},
                              {"requirement_id": "R2", "status": "supported", "evidence_ids": ["E2.2"],
                               "reason": "Nightly loading is ETL work."}]}
    m, _ = M.match_one(prof, jd, normalizer=NORM, as_of=AS_OF, judge_call=call, model="m")
    texts = " | ".join(n["text"] for n in R.job_notes(m, jd, prof))
    assert 'use the word "ETL" in that bullet' in texts            # one word, the posting's first
    assert " or ELT" not in texts and "Apache Airflow\"" not in texts
    assert 'use the word "deploy"' not in texts                     # the bullet already says "deployed"
    report, problems = R.build_report(prof, [(m, jd)])
    assert problems == []
    shown = [g["skill"] for g in report["show_on_resume"]]
    assert not any("deploy" in s for s in shown)                    # nothing to fix in the plan either
    assert any("etl" in s.lower() for s in shown)


def test_supported_pipeline_and_related_tool_do_not_prompt_keyword_substitution():
    profile = copy.deepcopy(PROFILES["07_messy_format"])
    profile["evidence"] = [{**profile["evidence"][0], "skills": [],
                            "source_text": "Built a data pipeline to load reports into Power BI."}]
    row = {"kind": "skill", "status": "resolved", "section": "Requirements", "qualification_any_of": None,
           "parsed_by": "llm", "priority": "required"}
    jd = {"job_id": "test", "snapshot_id": "snap_2026-12-11", "parser_version": "t", "requirements": [
        {**row, "id": "R1", "source_quote": "Build data pipelines", "skills_any_of": [{"raw": "data pipelines"}]},
        {**row, "id": "R2", "source_quote": "Familiarity with Tableau", "skills_any_of": [{"raw": "Tableau"}]}]}

    def call(messages, model):
        return {"judgments": [{"requirement_id": "R2", "status": "partial", "evidence_ids": ["E1.1"],
                               "reason": "Power BI is a related tool. This example does not show Tableau."}]}

    match, _ = M.match_one(profile, jd, normalizer=NORM, as_of=AS_OF, judge_call=call, model="m")
    report, problems = R.build_report(profile, [(match, jd)])
    assert problems == []
    assert report["jobs_within_reach"] == ["test"]
    assert report["show_on_resume"] == report["to_build"] == []
    assert [(c["requirement_id"], c["evidence_ids"]) for c in report["citations"]] == [("R1", ["E1.1"])]
    note, = report["jobs"][0]["notes"]
    assert note["type"] == "reframe" and note["cites"] == ["R2", "E1.1"]
    assert "does not show Tableau" in note["text"] and "use the word" not in note["text"]


@pytest.mark.parametrize("names, line, found", [
    (["deploy"], "Deployed it with TorchServe", True),
    (["ML"], "Built an HTML dashboard", False),        # "ML" inside "HTML" does not count
    (["ML"], "Led ML experiments", True),
    (["ETL", "ELT"], "Nightly loads into PostgreSQL", False),
    (["data pipelines"], "Built a data pipeline for retail orders.", True),
    (["Java"], "Built a JavaScript app.", False),
    (["SQL"], "Used SQLite for storage.", False),
])
def test_already_named(names, line, found):
    assert R.already_named(names, ["E1.1"], {"E1.1": line}) is found
