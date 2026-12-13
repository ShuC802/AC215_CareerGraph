"""Parser v6 through the real harness: v5 scores -> bands -> middle-band LLM -> parser v6.3."""
from __future__ import annotations

from careergraph_jobs.parse_contract import ParseConfig
from careergraph_jobs.parse_storage import ParseStore
from careergraph_jobs.prepared_parsing import parse_prepared_run
from fake_llm import v6_llm
from test_classifier import endpoint as classifier_endpoint
from test_prepared_parsing import setup_queue

TEXT = ("About the role\n"
        "We build data products for a fast-growing marketplace.\n"
        "Responsibilities\n"
        "- Build dashboards with Python for partner teams\n"
        "Requirements\n"
        "- Bachelor's degree and 1+ years of experience\n"
        "- Proficiency in SQL\n"
        "Tools:\n"
        "Spark\n"
        "Location: New York, NY\n")


def scores(text):
    """G / S / I per line: clear lines are high, one line sits in the middle band, the rest are low."""
    if "Bachelor" in text:
        return (0.97, 0.01, 0.0)
    if text.startswith("Proficiency in SQL") or text == "Tools: Spark":
        return (0.0, 0.98, 0.0)
    if text.startswith("Build dashboards"):
        return (0.0, 0.4, 0.0)            # middle band: the LLM decides
    if text.startswith("Location"):
        return (0.0, 0.0, 0.95)
    return (0.001, 0.002, 0.003)


def run(tmp_path, monkeypatch, **cfg):
    store = ParseStore(str(tmp_path))
    setup_queue(store, text=TEXT)
    with v6_llm() as llm, classifier_endpoint(score=scores) as service:
        monkeypatch.setenv("OPENAI_BASE_URL", llm["url"])
        monkeypatch.setenv("OPENAI_API_KEY", "fixture-only")
        summary = parse_prepared_run(store, ParseConfig(model="fixture-llm", classifier_url=service["url"], **cfg))
    status = store.read_json(summary["statuses_key"])[0]
    return store, summary, status, llm


def test_v6_selects_parses_and_keeps_job_facts(tmp_path, monkeypatch):
    store, summary, status, llm = run(tmp_path, monkeypatch)
    assert summary["quality"]["status"] == "healthy" and status["status"] == "parsed"
    result = store.read_json(status["result_key"])
    assert result["parser_version"] == "jd-parser-v6.3"
    rows = [(r["priority"], r["kind"], [s["raw"] for s in r["skills_any_of"] or []],
             [(p["degree"], p["min_years"]) for p in r["qualification_any_of"] or []]) for r in result["requirements"]]
    assert ("preferred", "skill", ["dashboards"], []) in rows          # duty line kept by the middle-band LLM
    assert ("preferred", "skill", ["Python"], []) in rows
    assert ("eligibility", "qualification", [], [("bachelor", 1.0)]) in rows
    assert ("required", "skill", ["SQL"], []) in rows
    assert ("required", "skill", ["Spark"], []) in rows                 # from the joined "Tools: Spark" line
    for r in result["requirements"]:
        assert r["source_quote"] in TEXT                                # verbatim, even for joined lines
    spark = next(r for r in result["requirements"] if r["skills_any_of"] and r["skills_any_of"][0]["raw"] == "Spark")
    assert spark["source_quote"] == "Tools:\nSpark"
    facts = store.read_json(status["facts_key"])
    assert [f["text"] for f in facts["job_facts"]] == ["Location: New York, NY"]
    assert facts["quotes_mapped"] == 1
    selection = store.read_json(status["attempt_key"] + "/selection.json")
    assert selection["bands"]["mid"] == 1 and selection["bands"]["keep"] == 4
    efforts = {c["kind"]: c["effort"] for c in llm["calls"]}
    assert efforts == {"select": None, "parser": "low"}               # benchmark settings
    level = store.read_json(status["level_key"])
    assert level["recommendation_eligible"] is True


def test_second_run_reuses_the_parse_without_llm_calls(tmp_path, monkeypatch):
    store = ParseStore(str(tmp_path))
    setup_queue(store, text=TEXT)
    with v6_llm() as llm, classifier_endpoint(score=scores) as service:
        monkeypatch.setenv("OPENAI_BASE_URL", llm["url"])     # part of the cache identity
        monkeypatch.setenv("OPENAI_API_KEY", "fixture-only")
        config = ParseConfig(model="fixture-llm", classifier_url=service["url"])
        first = parse_prepared_run(store, config)
        calls = len(llm["calls"])
        second = parse_prepared_run(store, config, run_id="prep1", parse_run_id="second")
    one, two = (store.read_json(s["statuses_key"])[0] for s in (first, second))
    assert one["status"] == "parsed" and two["status"] == "reused" and len(llm["calls"]) == calls
    assert store.read_json(two["facts_key"])["job_facts"] == store.read_json(one["facts_key"])["job_facts"]
