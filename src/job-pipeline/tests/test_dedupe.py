"""Skill requirements naming the same skills are merged before publishing."""

from careergraph_jobs.dedupe import dedupe_skills


def req(id, priority, names, kind="skill"):
    return {"id": id, "priority": priority, "kind": kind, "section": None, "source_quote": f"line {id}",
            "skills_any_of": [{"raw": n} for n in names] if names else None, "qualification_any_of": None,
            "parsed_by": "rule", "status": "resolved"}


def test_same_skills_keep_the_highest_priority_and_other_kinds_stay():
    parsed = {"job_id": "j", "snapshot_id": "s", "parser_version": "v", "requirements": [
        req("R1", "preferred", ["Python"]),                 # duty line
        req("R2", "required", ["python3"]),                 # alias of python -> same skill, higher priority
        req("R3", "preferred", ["Python", "R"]),            # different set: "Python or R"
        req("R4", "preferred", ["R", "Python"]),            # same set in another order
        req("R5", "required", None, kind="capability"),
        req("R6", "required", None, kind="capability"),     # capabilities are never merged
        req("R7", "preferred", ["SQL"]),
    ]}
    out, merged = dedupe_skills(parsed)
    assert [r["id"] for r in out["requirements"]] == ["R2", "R3", "R5", "R6", "R7"]
    assert merged == 2
