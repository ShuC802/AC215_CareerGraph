"""Parser v6.3 and selection v5: the cases from integration spec section 7, plus the repo glue."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src" / "jd-parser"), str(ROOT / "schemas")]
import cg_v5  # noqa: E402
import parser_v6 as P  # noqa: E402
import select_v5 as S  # noqa: E402
import v6_pipeline as V  # noqa: E402


@pytest.mark.parametrize("text,names,groups", [
    ("SQL, R, Python, or Excel", ["SQL", "R", "Python", "Excel"], [["SQL", "R", "Python", "Excel"]]),
    ("SQL and a scripting language such as Python or R", ["SQL", "scripting language", "Python", "R"],
     [["SQL"], ["scripting language", "Python", "R"]]),
    ("Python/R and SQL", ["Python", "R", "SQL"], [["Python", "R"], ["SQL"]]),
    ("cloud platforms (AWS, GCP, Azure)", ["cloud platforms", "AWS", "GCP", "Azure"],
     [["cloud platforms", "AWS", "GCP", "Azure"]]),
    ("Python, SQL and Spark", ["Python", "SQL", "Spark"], [["Python"], ["SQL"], ["Spark"]]),
])
def test_group_names(text, names, groups):
    assert P.group_names(text, names) == groups


def test_simple_skills_keeps_slashes_inside_known_tokens():
    assert P.simple_skills("Experience with A/B testing and CI/CD") == [["A/B testing", "CI/CD"]]
    assert P.simple_skills("Proficiency in Python or R") == [["Python", "R"]]
    assert P.simple_skills("Experience with building data tools") is None


def test_vocab_names_use_the_shared_alias_table():
    assert Path(P.VOCAB_PATH) == ROOT / "data" / "aliases.json"
    assert P.vocab_names("Spark, Airflow, or dbt; excel at communication") == ["Spark", "Airflow", "dbt"]
    assert P.vocab_names("go to market with Foundry") == []
    assert P.vocab_names("R&D experience") == []


def test_ok_path_needs_the_number_and_degree_in_the_line():
    assert P._ok_path({"degree": "master", "min_years": 3}, "Master's degree and 3+ years") == \
        {"degree": "master", "min_years": 3.0}
    assert P._ok_path({"degree": "phd", "min_years": 3}, "Master's degree and 3+ years") is None
    assert P._ok_path({"degree": "any", "min_years": 5}, "3+ years") is None
    assert P._ok_path({"degree": "any", "min_years": None}, "a degree") is None


def test_select_bands_at_the_thresholds():
    lines = [{"n": n, "text": f"line {n}", "section_heading": "", "sub_heading": ""} for n in (1, 2, 3, 4)]
    scores = np.array([[0.0, 0.9, 0.0], [0.0, 0.0099, 0.0], [0.01, 0.0, 0.0], [0.6, 0.95, 0.1]])
    asked = []

    def ask(messages):
        asked.append(messages[1]["content"])
        return {"lines": [{"n": 3, "G": ["line 3"]}]}

    picked, trace = S.select(lines, scores, ask, "guide", "Data Analyst", "Acme")
    assert [t["band"] for t in trace] == ["keep", "drop", "mid", "keep"]
    assert picked == {1: {"S"}, 3: {"G"}, 4: {"G", "S"}}
    assert len(asked) == 1 and "*3:" in asked[0] and "*1:" not in asked[0]


def scored(text, score):
    return {"model": "m", "lines": [{**{k: r[k] for k in V.LINE_FIELDS}, **dict(zip("GSI", score(r["text"])))}
                                    for r in cg_v5.prepare(text)]}


def test_validate_scored_rejects_lines_that_are_not_cg_v5():
    text = "Requirements\n- Python\n- SQL"
    good = scored(text, lambda t: (0, 0.99, 0))
    V.validate_scored(text, good)
    bad = scored(text, lambda t: (0, 0.99, 0))
    bad["lines"][1]["section_heading"] = "Something else"
    with pytest.raises(ValueError):
        V.validate_scored(text, bad)
    bad = scored(text, lambda t: (0, 1.5, 0))
    with pytest.raises(ValueError):
        V.validate_scored(text, bad)


def test_run_maps_joined_lines_back_to_verbatim_quotes():
    text = "Requirements\n- Proficiency in SQL\nTools:\nSpark\nLocation: Austin, TX"
    pred = scored(text, lambda t: (0, 0.0, 0.95) if t.startswith("Location") else
                  (0, 0.98, 0) if ("SQL" in t or "Spark" in t) else (0.001, 0.001, 0.001))
    asked = []

    def parser_llm(messages):
        asked.append(messages[1]["content"])
        return {"lines": []}

    job = {"job_id": "j", "snapshot_id": "snap_2026-12-11", "title": "Data Engineer", "company": "Acme",
           "description_text": text}
    out = V.run(job, pred, lambda m: pytest.fail("no middle-band line"), parser_llm)
    quotes = {r.skills_any_of[0].raw: r.source_quote for r in out["jdreq"].requirements if r.skills_any_of}
    assert quotes == {"SQL": "Proficiency in SQL", "Spark": "Tools:\nSpark"}
    assert all(q in text for q in quotes.values()) and out["quotes_mapped"] == 1
    assert [f["text"] for f in out["job_facts"]] == ["Location: Austin, TX"]
    assert out["bands"] == {"keep": 3, "mid": 0, "drop": 1}
    assert out["jdreq"].check_quotes(text) == []


def test_versions_hash_the_prompts_and_alias_table():
    v = V.versions()
    assert v["parser_version"] == "jd-parser-v6.3" and v["select_version"] == "select-v5"
    assert v["effort"] == {"select": "default", "parser": "low"}
    assert {"guide_sha256", "parser_prompt_sha256", "vocab_sha256"} <= set(v)
