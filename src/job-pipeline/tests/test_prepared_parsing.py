"""Prepared queue orchestration with real HTTP and spawned, killable job workers."""
from dataclasses import replace
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from careergraph_jobs.contract import sha256  # noqa: E402
from careergraph_jobs.storage import jsonl  # noqa: E402
from careergraph_jobs.parse_contract import ParseConfig  # noqa: E402
from careergraph_jobs.parse_level import infer_level  # noqa: E402
from careergraph_jobs.parse_storage import ParseStore, put_once  # noqa: E402
from careergraph_jobs.prepared_parsing import ParsingDegraded, parse_prepared_run, prepare  # noqa: E402
from parsing_fixtures import hang, crash, reject, reject_second, wrong_quote  # noqa: E402
from test_classifier import MODEL, OTHER, endpoint as raw_endpoint  # noqa: E402

TEXT = "Requirements\nProficiency in SQL"


@pytest.fixture(autouse=True)
def llm_service(monkeypatch):
    from fake_llm import v6_llm

    with v6_llm() as llm:
        monkeypatch.setenv("OPENAI_BASE_URL", llm["url"])
        monkeypatch.setenv("OPENAI_API_KEY", "fixture-only")
        yield llm


def skill_lines(text):
    """Like the real model: headings score low, requirement lines are clearly S."""
    return (0.001, 0.001, 0.001) if text in {"Requirements"} or text.endswith(":") else (0.0, 0.99, 0.0)


def endpoint(**kwargs):
    return raw_endpoint(score=skill_lines, **kwargs)


def setup_queue(store, *, run="prep1", text=TEXT, ids=("fixture-one",), status="CLOSED", snapshot="snap_2026-11-28", title="Data Scientist"):
    jobs = [{"job_id": job_id, "snapshot_id": snapshot, "title": title,
             "description_text": text, "content_hash": "sha256:" + sha256(text), "source_status": status}
            for job_id in ids]
    queue = jsonl(jobs)
    store.write_bytes(f"runs/{run}/parse_queue.jsonl", queue)
    store.write_json(f"runs/{run}/summary.json", {"run_id": run,
        "parse_queue_key": f"runs/{run}/parse_queue.jsonl", "artifact_sha256": {"parse_queue": sha256(queue)},
        "lifecycle": {"parse_queue_count": len(jobs)}})
    store.write_json("prepared/current.json", {"run_id": run}, create_only=False)
    return jobs


def config(service, **kwargs):
    return ParseConfig(model="fixture-llm", classifier_url=service["url"], **kwargs)


def test_closed_tracker_job_is_parsed_and_same_run_resumes_without_endpoint(tmp_path):
    store = ParseStore(str(tmp_path))
    setup_queue(store)
    with endpoint() as service:
        cfg = config(service)
        first = parse_prepared_run(store, cfg, parse_run_id="parse1")
        assert first["counts"]["parsed"] == 1
        assert first["llm_calls"] == 1  # One parser call: "Proficiency in SQL" asks whether more is needed.
        assert service["posts"] == 1
        row = store.read_json(first["statuses_key"])[0]
        parsed = store.read_json(row["result_key"])
        assert row["result_key"].endswith("/result.json")
        assert parsed["requirements"][0]["source_quote"] == "Proficiency in SQL"
        assert "adapter" not in row["identity"]
    second = parse_prepared_run(store, cfg, run_id="prep1", parse_run_id="parse1")
    assert second["counts"]["reused"] == 1
    assert second["llm_calls"] == 0
    assert first["summary_key"] != second["summary_key"]


def test_new_run_reuses_parse_with_new_snapshot_and_no_inference(tmp_path):
    store = ParseStore(str(tmp_path))
    setup_queue(store)
    with endpoint() as service:
        cfg = config(service)
        parse_prepared_run(store, cfg, parse_run_id="parse1")
        setup_queue(store, run="prep2", snapshot="snap_2026-11-29", title="Data Scientist Intern")
        second = parse_prepared_run(store, cfg, parse_run_id="parse2")
        assert second["counts"]["reused"] == 1
        assert service["posts"] == 1
        row = store.read_json(second["statuses_key"])[0]
        assert store.read_json(row["result_key"])["snapshot_id"] == "snap_2026-11-29"
        assert store.read_json(row["level_key"])["level"] == "intern"


def test_changed_rule_creates_new_parse_and_reuses_classifier_scores(tmp_path):
    store = ParseStore(str(tmp_path))
    setup_queue(store)
    with endpoint() as service:
        cfg = config(service)
        parse_prepared_run(store, cfg, parse_run_id="parse1")
        second = parse_prepared_run(store, replace(cfg, model="another-llm"), parse_run_id="parse2")
        assert second["counts"]["parsed"] == 1
        assert service["posts"] == 1


def test_failed_job_does_not_erase_success_and_retry_only_failed_jobs(tmp_path):
    store = ParseStore(str(tmp_path))
    setup_queue(store, ids=("fixture-one", "fixture-two"))
    with endpoint() as service:
        cfg = config(service)
        with pytest.raises(ParsingDegraded) as failure:
            parse_prepared_run(store, cfg, parse_run_id="parse1", worker_target=reject_second)
        assert failure.value.summary["counts"]["failed"] == 1
        assert failure.value.summary["counts"]["parsed"] == 1
        statuses = store.read_json(failure.value.summary["statuses_key"])
        assert next(row for row in statuses if row["status"] == "failed")["stage"] == "parser"
        again = parse_prepared_run(store, cfg, parse_run_id="parse1")
        assert again["counts"]["parsed"] == again["counts"]["reused"] == 1
        assert again["counts"]["failed"] == 0
        assert again["summary_key"] != failure.value.summary["summary_key"]


def test_same_jd_old_parse_can_be_carried_with_explicit_old_identity(tmp_path):
    store = ParseStore(str(tmp_path))
    setup_queue(store)
    with endpoint() as service:
        cfg = config(service)
        first = parse_prepared_run(store, cfg, parse_run_id="parse1")
        newer = replace(cfg, model="new-fixture-llm")
        with pytest.raises(ParsingDegraded) as error:
            parse_prepared_run(store, newer, parse_run_id="parse2", worker_target=reject)
        assert error.value.summary["counts"]["carried_forward"] == 1
        row = store.read_json(error.value.summary["statuses_key"])[0]
        assert row["result_identity"]["llm"]["model"] == cfg.model
        assert row["identity"]["llm"]["model"] == newer.model
        assert row["error_type"] == "ValueError" and row["stage"] == "parser"
        assert store.read_json(first["statuses_key"])[0]["result_key"] != row["result_key"]


def test_changed_jd_cannot_use_old_parse_after_failure(tmp_path):
    store = ParseStore(str(tmp_path))
    setup_queue(store)
    with endpoint() as service:
        cfg = config(service)
        parse_prepared_run(store, cfg, parse_run_id="parse1")
        setup_queue(store, run="prep2", text=TEXT + "\nProficiency in Python")
        with pytest.raises(ParsingDegraded) as error:
            parse_prepared_run(store, cfg, parse_run_id="parse2", worker_target=reject)
        assert error.value.summary["counts"]["failed"] == 1
        assert error.value.summary["counts"]["carried_forward"] == 0


def test_ungrounded_parser_output_is_rejected(tmp_path):
    store = ParseStore(str(tmp_path))
    setup_queue(store)
    with endpoint() as service:
        with pytest.raises(ParsingDegraded) as error:
            parse_prepared_run(store, config(service), worker_target=wrong_quote)
        row = store.read_json(error.value.summary["statuses_key"])[0]
        assert row["stage"] == "validation" and "quotes" in row["error"]


@pytest.mark.parametrize("damage", ["checksum", "count", "duplicate", "content_hash"])
def test_invalid_queue_fails_before_endpoint_or_run_writes(tmp_path, damage):
    store = ParseStore(str(tmp_path))
    jobs = setup_queue(store)
    if damage == "count":
        summary = store.read_json("runs/prep1/summary.json")
        summary["lifecycle"]["parse_queue_count"] = 2
        store.write_json("runs/prep1/summary.json", summary, create_only=False)
    else:
        if damage == "duplicate":
            jobs.append(jobs[0])
        elif damage == "content_hash":
            jobs[0]["content_hash"] = "sha256:wrong"
        raw = jsonl(jobs)
        store.write_bytes("runs/prep1/parse_queue.jsonl", raw, create_only=False)
        if damage != "checksum":
            summary = store.read_json("runs/prep1/summary.json")
            summary["artifact_sha256"]["parse_queue"] = sha256(raw)
            summary["lifecycle"]["parse_queue_count"] = len(jobs)
            store.write_json("runs/prep1/summary.json", summary, create_only=False)
        else:
            store.write_bytes("runs/prep1/parse_queue.jsonl", raw + b"\n", create_only=False)
    with endpoint() as service:
        with pytest.raises(ValueError):
            prepare(store, config(service))
        assert service["gets"] == service["posts"] == 0
        assert not store.list_keys("parsing")


def test_missing_model_or_classifier_fails_before_model_calls(tmp_path):
    store = ParseStore(str(tmp_path))
    setup_queue(store)
    with endpoint() as service:
        for cfg in [replace(config(service), model=""), replace(config(service), classifier_url="")]:
            with pytest.raises(ValueError):
                prepare(store, cfg)
        assert service["gets"] == 0
        assert not store.list_keys("parsing")


def test_frozen_run_rejects_rule_changes_and_queue_changes(tmp_path):
    store = ParseStore(str(tmp_path))
    setup_queue(store)
    with endpoint() as service:
        cfg = config(service)
        prepare(store, cfg, parse_run_id="parse1")
        with pytest.raises(ValueError, match="Immutable"):
            prepare(store, replace(cfg, model="another-llm"), parse_run_id="parse1")


def test_worker_is_actually_terminated_at_deadline(tmp_path):
    store = ParseStore(str(tmp_path))
    setup_queue(store)
    with endpoint() as service:
        start = time.monotonic()
        with pytest.raises(ParsingDegraded) as error:
            parse_prepared_run(store, config(service, job_timeout=2), worker_target=hang)
        assert time.monotonic() - start < 5
        row = store.read_json(error.value.summary["statuses_key"])[0]
        assert row["error_type"] == "JobDeadlineExceeded"
        time.sleep(0.2)
        assert not any("should_never_exist" in key for key in store.list_keys("parsing"))


def test_worker_crash_is_accounted_for(tmp_path):
    store = ParseStore(str(tmp_path))
    setup_queue(store)
    with endpoint() as service:
        with pytest.raises(ParsingDegraded) as error:
            parse_prepared_run(store, config(service), worker_target=crash)
        row = store.read_json(error.value.summary["statuses_key"])[0]
        assert row["error_type"] == "WorkerExited"


def test_empty_queue_needs_no_models(tmp_path):
    store = ParseStore(str(tmp_path))
    setup_queue(store, ids=())
    result = parse_prepared_run(store, ParseConfig(model="fixture", classifier_url="https://unused.example"))
    assert result["job_count"] == result["llm_calls"] == 0


def test_immutable_writes_accept_identical_retry_but_reject_changed_value(tmp_path):
    store = ParseStore(str(tmp_path))
    put_once(store, "record.json", {"a": 1})
    put_once(store, "record.json", {"a": 1})
    with pytest.raises(ValueError):
        put_once(store, "record.json", {"a": 2})


def test_metadata_outage_is_accounted_without_repeated_prediction_calls(tmp_path):
    store = ParseStore(str(tmp_path))
    setup_queue(store, ids=("fixture-one", "fixture-two"))
    with raw_endpoint(metadata_status=503) as service:
        with pytest.raises(ParsingDegraded) as error:
            parse_prepared_run(store, replace(config(service), max_attempts=1))
        assert error.value.summary["counts"]["failed"] == 2
        assert service["gets"] == 1 and service["posts"] == 0
        assert all(row["stage"] == "classifier_version" for row in store.read_json(error.value.summary["statuses_key"]))


def test_primary_recovers_before_reusing_a_backup_parse(tmp_path):
    store = ParseStore(str(tmp_path))
    setup_queue(store)
    with endpoint(responses=[503]) as primary, endpoint(model=OTHER) as backup:
        cfg = config(primary, backup_url=backup["url"], max_attempts=1)
        first = parse_prepared_run(store, cfg)
        assert store.read_json(first["statuses_key"])[0]["classifier_model"] == OTHER
        setup_queue(store, run="prep2")
        second = parse_prepared_run(store, cfg)
        assert second["counts"]["parsed"] == 1
        assert store.read_json(second["statuses_key"])[0]["classifier_model"] == MODEL
        assert primary["posts"] == 2 and backup["posts"] == 1


def requirement(years=None, *, quote=None, paths=None, priority="required", status="resolved", id="C1",
                kind="experience"):
    if quote is None:
        quote = f"{years}+ years of experience" if years is not None else "Degree in a related field"
    return SimpleNamespace(id=id, priority=priority, status=status, source_quote=quote, kind=kind,
        qualification_any_of=[SimpleNamespace(degree="any", min_years=years)] if paths is None and years is not None
                             else [SimpleNamespace(degree="any", min_years=v) for v in paths] if paths is not None else None)


@pytest.mark.parametrize("rows,level,eligible,minimum", [
    ([requirement(2)], "new_grad", True, 2),
    ([requirement(3)], None, False, 3),
    ([requirement(paths=[3, 1], quote="BS + 3 years or MS + 1 year of experience")], "new_grad", True, 1),
    ([requirement(paths=[3, None], quote="3 years of experience or a PhD")], "new_grad", True, 0),
    ([requirement(paths=[None], quote="Bachelor's degree", kind="education")], None, True, None),
    ([requirement(1), requirement(3, id="C2")], None, False, 3),
    ([requirement(5, priority="preferred")], None, True, None),
    # Regression: needs_review rows used to be skipped, so 5-year minimums were recommended.
    ([requirement(5, status="needs_review")], None, False, 5),
    # Regression: "unspecified" priority (plain Qualifications heading) still excludes.
    ([requirement(5, priority="unspecified")], None, False, 5),
    ([requirement(quote="2–4 years of Python experience")], "new_grad", True, 2),
    ([requirement(quote="3+ years of Python experience")], None, False, 3),
    ([requirement(quote="Two years of industry experience")], "new_grad", True, 2),
    ([requirement(quote="3 years of experience or equivalent training")], None, True, None),
    # Regression (release run_tracker-2026-11-29): an "or" that only lists fields or titles
    # used to hide the minimum, so 81 mid/senior postings were published as new grad.
    ([requirement(quote="5+ years of experience as a Data Engineer, Analytics Engineer or in a similar "
                        "Data Science & Analytics role")], None, False, 5),
    ([requirement(quote="7+ years of experience in data science or analytics within an ads platform, "
                        "marketplace, or performance-oriented business")], None, False, 7),
    ([requirement(quote="3+ years of industry experience in applied ML/AI, inclusive of an MS or PhD "
                        "in Computer Science")], None, True, None),
    # Real alternatives still lower the minimum or stay uncertain.
    ([requirement(quote="1-4+ years of professional experience for PhDs or 3-5+ years for Master's")],
     "new_grad", True, 1),
    ([requirement(quote="5+ years of experience, or a Master's degree and 3+ years of experience")],
     None, False, 3),
    # A degree later in the sentence is not an alternative to the years.
    ([requirement(quote="5+ years of experience in data science or analytics; Master's degree preferred")],
     None, False, 5),
    ([requirement(quote="3+ years of experience in Python or R; BS in Computer Science")], None, False, 3),
    ([requirement(quote="4+ years of experience or an advanced degree in Statistics")], None, True, None),
    # Qualification paths listed on separate lines are alternatives: the easiest counts.
    ([requirement(quote="Diploma and 3 to 5 years of experience with analytic tools"),
      requirement(quote="Bachelor's degree and 1 to 3 years of experience in data analysis", id="C2")],
     "new_grad", True, 1),
    ([requirement(quote="Bachelor's degree and 5+ years of experience"),
      requirement(quote="Master's degree and 3+ years of experience", id="C2")], None, False, 3),
    # A path does not cancel a separate experience requirement.
    ([requirement(quote="Bachelor's degree and 1 year of experience"),
      requirement(quote="4+ years of experience with production ML systems", id="C2")], None, False, 4),
    ([requirement(quote="4+ years of experience or a PhD in a quantitative field")], None, True, None),
    ([requirement(quote="2 years of experience in SQL or Python")], "new_grad", True, 2),
    # Maxima never exclude, even if the LLM stored them as a minimum.
    ([requirement(paths=[3], quote="Up to 3 years of experience")], None, True, None),
    ([requirement(quote="less than two years of experience")], None, True, None),
    ([requirement(quote="Graduating within 2 years", kind="education")], None, True, None),
    # Company history misread as a requirement (seen in MS2 output) never excludes.
    ([requirement(quote="for more than 90 years, our innovative drive", kind="qualification")], None, True, None),
    ([requirement(quote="30+ years of experience leading our industry", kind="qualification")], None, True, None),
    ([], None, True, None),
])
def test_level_policy(rows, level, eligible, minimum):
    value = infer_level("Data Scientist", SimpleNamespace(requirements=rows))
    assert (value["level"], value["recommendation_eligible"], value["required_min_years"]) == (level, eligible, minimum)


def test_title_level_takes_precedence():
    result = infer_level("Data Scientist Intern", SimpleNamespace(requirements=[requirement(5)]))
    assert result["level"] == "intern" and result["reason"] == "title"


def test_defaults_tolerate_isolated_failures_and_cache_ignores_source_edits():
    from careergraph_jobs.prepared_parsing import failure_category
    cfg = ParseConfig(model="m", classifier_url="http://classifier")
    assert (cfg.max_failure_rate, cfg.max_carry_rate) == (0.05, 0.2)
    identity = cfg.identity()
    assert cfg.parser == "v6" and "code_sha256" not in identity
    # Every v6 setting that changes output is in the cache key: versions, prompts, alias table, effort.
    assert identity["select_version"] == "select-v5" and identity["parser_version"] == "jd-parser-v6.3"
    assert identity["thresholds"] == [0.9, 0.01] and identity["effort"] == {"select": "default", "parser": "low"}
    assert len(identity["guide_sha256"]) == len(identity["vocab_sha256"]) == 64
    assert failure_category({"error_type": "TimeoutError", "error": "x"}) == "timeout"
    assert failure_category({"error_type": "ValueError", "error": "LLM omitted candidate IDs"}) == "llm_schema"
    assert failure_category({"stage": "storage", "error_type": "OSError", "error": "disk"}) == "storage:OSError"


def test_smoke_phase_stops_a_systematically_failing_batch_early(tmp_path):
    from careergraph_jobs.prepared_parsing import SMOKE_JOBS
    store = ParseStore(str(tmp_path))
    ids = tuple(f"fixture-{n}" for n in range(SMOKE_JOBS + 5))
    setup_queue(store, ids=ids)
    with endpoint() as service:
        with pytest.raises(ParsingDegraded) as error:
            parse_prepared_run(store, config(service), parse_run_id="parse1", worker_target=reject)
    summary = error.value.summary
    assert summary["smoke_aborted"] is True
    assert summary["job_count"] == len(ids) and summary["processed_count"] == SMOKE_JOBS
    assert len(store.read_json(summary["statuses_key"])) == SMOKE_JOBS


def test_healthy_smoke_phase_continues_to_the_whole_queue(tmp_path):
    from careergraph_jobs.prepared_parsing import SMOKE_JOBS
    store = ParseStore(str(tmp_path))
    ids = tuple(f"fixture-{n}" for n in range(SMOKE_JOBS + 3))
    setup_queue(store, ids=ids)
    with endpoint() as service:
        summary = parse_prepared_run(store, config(service), parse_run_id="parse1")
    assert summary["smoke_aborted"] is False and summary["processed_count"] == len(ids)
    assert summary["counts"]["parsed"] + summary["counts"]["reused"] == len(ids)
