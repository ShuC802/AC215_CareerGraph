"""Offline tests for the recommender (no LLM). Run from src/recommender:  uv run --extra dev pytest -q"""

import copy
import json
import sys
from datetime import date
from pathlib import Path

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


def test_one_jd_line_gives_one_note_with_bullet_text():
    notes = notes_for("07_messy_format", "mercor_de")
    line = [n for n in notes if "R2" in n["cites"]]
    assert len(line) == 1                                                # R1-R4 share one JD sentence
    n = line[0]
    assert n["type"] == "reframe" and {"R1", "R2", "R3", "R4", "E2.1", "E1.2"} <= set(n["cites"])
    assert '"wrote ad-hoc SQL for finance"' in n["text"]                 # quotes the resume line
    assert "Python is only in your skills list" in n["text"]
    assert "dbt ✓ (E1.2)" in n["text"]                                  # names the alternative actually used
    assert n["text"].startswith("Proven experience in data engineering, with strong knowledge of SQL, Python, and…")


def test_eligibility_notes_come_first():
    notes = notes_for("01_wrapped_bullets", "lyft_de_intern")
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
    report, problems = R.build_report(PROFILES["07_messy_format"], pairs_for("07_messy_format"), max_notes=2)
    assert problems == []
    for job in report["jobs"]:
        assert len(job["notes"]) <= 2
    assert any(job["more_notes"] > 0 for job in report["jobs"])


def test_ineligible_jobs_rank_last():
    report, _ = R.build_report(PROFILES["09_ms_stats_student"], pairs_for("09_ms_stats_student"))
    elig = [j["eligibility"] for j in report["jobs"]]
    first_not_met = elig.index("not_met")
    assert all(e == "not_met" for e in elig[first_not_met:])
    assert [j["rank"] for j in report["jobs"]] == list(range(1, len(elig) + 1))


def jobs_of(item):
    return {j["job_id"] for j in item["jobs"]}


def test_show_on_resume_vs_to_build():
    report, problems = R.build_report(PROFILES["07_messy_format"], pairs_for("07_messy_format", make_judge()))
    assert problems == []
    show = {g["skill"]: g for g in report["show_on_resume"]}
    build = {g["name"]: g for g in report["to_build"]}
    # Python is in 07's skills list but no bullet uses it -> a resume fix, not something to learn
    assert "python" in show and "python" not in build
    assert jobs_of(show["python"]) == {"old:4569", "old:9746", "src:1787486aa4792c7cab27"}
    # Spark is nowhere -> to build; "Spark or Hadoop" (Stripe DS) is folded into Spark.
    # Names are spelled as the resume lists them ("python"), else as the posting does ("Spark").
    assert not {"spark or hadoop", "Spark or Hadoop", "spark"} & set(build) and build["Spark"]["kind"] == "skill"
    assert jobs_of(build["Spark"]) == {"old:9746", "src:1787486aa4792c7cab27"}
    # jobs 07 is not eligible for (Lyft, Pinterest) are not within reach and not counted
    assert not set(report["jobs_within_reach"]) & {"old:16873", "old:43303"}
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
    assert where in show["python"]["jobs"]                               # listed, but no bullet uses it -> show it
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
    jd = {"job_id": "j", "requirements": [{"id": rid, "source_quote": quote} for rid, quote in
                                          (("R1", "Build data pipelines"), ("R2", "Design dashboards"))]}

    def match(action, r1, r2):
        return {"job_id": "j", "recommendation": {"action": action}, "results": [
            {"requirement_id": rid, "priority": "required", "method": "llm", "status": status}
            for rid, status in (("R1", r1), ("R2", r2))]}

    def marked(saved, whole=(("j", "R1"),)):
        items = [{"name": "pipelines", "kind": "capability",
                  "jobs": [{"job_id": "j", "requirement_id": "R1", "priority": "required"}]}]
        R.mark_if_closed(items, [(saved, jd)], set(whole))
        return items[0]["jobs"][0].get("if_closed")

    assert marked(match("build", "insufficient", "supported")) == "apply"      # the only required gap
    assert marked(match("build", "insufficient", "partial")) == "reframe"      # the rest is partly shown
    assert marked(match("build", "insufficient", "uncertain")) == "needs_review"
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
    report, problems = R.build_report(PROFILES["13_cs_undergrad"], pairs_for("13_cs_undergrad", make_judge()))
    assert problems == [] and report["to_build"]
    assert not any("if_closed" in j for g in report["to_build"] for j in g["jobs"])


def test_jobs_out_of_reach_do_not_fill_the_lists():
    # without the LLM, every capability is "uncertain": no job reaches 50% required coverage
    report, problems = R.build_report(PROFILES["09_ms_stats_student"], pairs_for("09_ms_stats_student"))
    assert problems == [] and report["jobs_within_reach"] == []
    assert report["show_on_resume"] == [] and report["to_build"] == []


def test_capability_gaps_merge_identical_jd_text_and_skip_soft_skills():
    judge = make_judge(["AI tools", "communicat", "PhD or MSc"])
    report, problems = R.build_report(PROFILES["10_senior_data_analyst"], pairs_for("10_senior_data_analyst", judge))
    assert problems == []
    caps = {g["name"]: g for g in report["to_build"] if g["kind"] == "capability"}
    ai = next(g for n, g in caps.items() if n.startswith("Proficiency with AI tools"))
    # the same sentence in Stripe DS (required) and Stripe DA (preferred) becomes one gap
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
    # Lyft R5 shares its line with R4 (SQL, supported for 09): the gap must not read as "SQL missing"
    assert "Knowledge of SQL and data modeling fundamentals (besides SQL)" in names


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
