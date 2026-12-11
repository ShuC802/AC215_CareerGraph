"""state: new / changed / unchanged, closing rules, and the queue the parse step reads."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from careergraph_jobs import collect as C
from careergraph_jobs.state import state
from careergraph_jobs.storage import ObjectStore, jsonl, read_jsonl

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "schemas"))
from models import Job  # noqa: E402

TEXT = "Requirements\n- 2+ years of SQL and Python experience building data pipelines.\n" * 6


def row(n, company="greenhouse:acme", text=TEXT, title="Data Analyst"):
    return {"job_id": f"job_{n}", "company": company.split(":")[1].title(), "company_code": company,
            "provider": company.split(":")[0], "source_job_id": str(n), "title": title,
            "role_family": "DA", "intern": False, "location": "Austin, TX", "url": f"https://x/{n}",
            "posted_at": "2026-12-01", "description_text": text, "jd_hash": C.jd_hash(title, text)}


FILLER = {f"greenhouse:f{n}": "ok" for n in range(40)}   # other companies, all fine, no target jobs


def day(store, run_id, rows, statuses):
    """Write what collect would have written for one day, then run state."""
    statuses = {**FILLER, **statuses}
    prefix = f"daily/{run_id}"
    data = jsonl(rows)
    store.write_bytes(f"{prefix}/jobs.jsonl", data, create_only=False)
    store.write_json(f"{prefix}/companies.json",
                     [{"code": code, "status": s, "provider": code.split(":")[0], "name": code}
                      for code, s in statuses.items()], create_only=False)
    store.write_json(f"{prefix}/summary.json", {
        "jobs_key": f"{prefix}/jobs.jsonl", "jobs_sha256": C.sha(data.decode()),
        "companies_key": f"{prefix}/companies.json",
        "company_status": {s: list(statuses.values()).count(s) for s in set(statuses.values())}},
        create_only=False)
    summary = state(store, run_id)
    queue = {j["job_id"]: j for j in read_jsonl(store.read_bytes(summary["parse_queue_key"]))}
    return summary, queue


OK = {"greenhouse:acme": "ok", "greenhouse:beta": "ok"}


def test_lifecycle_over_several_days(tmp_path):
    store = ObjectStore(str(tmp_path))
    s1, q1 = day(store, "run_2026-12-01", [row(1), row(2), row(3, "greenhouse:beta")], OK)
    assert s1["change_counts"] == {"new": 3} and s1["previous_run_id"] is None

    # Day 2: job 1 reformatted only, job 2 really changed, job 3's company failed.
    reformatted = TEXT.replace("- 2+", "•  2+")
    s2, q2 = day(store, "run_2026-12-02",
                 [row(1, text=reformatted), row(2, text=TEXT.replace("2+", "5+"))],
                 {"greenhouse:acme": "ok", "greenhouse:beta": "failed"})
    assert s2["change_counts"] == {"changed": 1, "stale": 1, "unchanged": 1}
    # Unchanged keeps yesterday's exact text, so its parse (keyed by text hash) is reused.
    assert q2["job_1"]["description_text"] == TEXT and q2["job_1"]["content_hash"] == q1["job_1"]["content_hash"]
    assert "5+" in q2["job_2"]["description_text"]
    assert q2["job_3"]["lifecycle_status"] == "stale"
    assert q2["job_1"]["first_seen_at"] == "2026-12-01"

    # Day 3: job 2 not listed while its company polled fine -> missing (still published).
    s3, q3 = day(store, "run_2026-12-03", [row(1)], {"greenhouse:acme": "ok", "greenhouse:beta": "empty"})
    assert q3["job_2"]["lifecycle_status"] == "missing"
    # Day 4: second consecutive miss -> closed. Job 3 is still within 7 days of last being seen.
    s4, q4 = day(store, "run_2026-12-04", [row(1)], {"greenhouse:acme": "ok", "greenhouse:beta": "partial"})
    assert "job_2" not in q4 and s4["change_counts"]["closed"] == 1
    closed = read_jsonl(store.read_bytes(s4["closed_key"]))
    assert [(c["job_id"], c["closed_reason"]) for c in closed] == [("job_2", "not_listed")]
    assert q4["job_3"]["lifecycle_status"] == "stale"
    # Day 9: job 3's company has not been polled for more than 7 days -> closed.
    s9, q9 = day(store, "run_2026-12-09", [row(1)], {"greenhouse:acme": "ok", "greenhouse:beta": "failed"})
    assert sorted(q9) == ["job_1"]
    assert read_jsonl(store.read_bytes(s9["closed_key"]))[0]["closed_reason"] == "company_not_polled"


def test_job_that_reappears_resets_its_misses(tmp_path):
    store = ObjectStore(str(tmp_path))
    day(store, "run_2026-12-01", [row(1)], OK)
    _, q = day(store, "run_2026-12-02", [], OK)
    assert q["job_1"]["lifecycle_status"] == "missing"
    _, q = day(store, "run_2026-12-03", [row(1)], OK)
    assert q["job_1"]["lifecycle_status"] == "open"
    _, q = day(store, "run_2026-12-04", [], OK)
    assert q["job_1"]["lifecycle_status"] == "missing"   # one miss again, not two


def test_retry_is_stable_and_old_runs_cannot_rewind(tmp_path):
    store = ObjectStore(str(tmp_path))
    first, _ = day(store, "run_2026-12-01", [row(1)], OK)
    assert state(store, "run_2026-12-01") == first
    day(store, "run_2026-12-02", [row(1)], OK)
    store.write_json("daily/run_2026-11-30/summary.json", {}, create_only=False)
    with pytest.raises(ValueError, match="rewind"):
        state(store, "run_2026-11-30")


def test_refuses_a_day_with_no_successful_company(tmp_path):
    store = ObjectStore(str(tmp_path))
    with pytest.raises(ValueError, match="No company"):
        day(store, "run_2026-12-01", [], {**{code: "failed" for code in FILLER}, "greenhouse:acme": "failed"})


def test_queue_rows_are_valid_jobs_and_pass_the_parse_step_checks(tmp_path, monkeypatch):
    from careergraph_jobs.parse_contract import ParseConfig
    from careergraph_jobs.prepared_parsing import prepare

    store = ObjectStore(str(tmp_path))
    intern = row(2, title="Data Analyst Intern")
    intern["intern"] = True
    _, queue = day(store, "run_2026-12-01", [row(1), intern], OK)
    for job in queue.values():
        Job.model_validate({k: v for k, v in job.items() if k in Job.model_fields} | {"level": job["level"] or "new_grad"})
    assert queue["job_2"]["level"] == "intern" and queue["job_1"]["level"] is None
    config = ParseConfig(model="m", classifier_url="http://classifier.invalid")
    import careergraph_jobs.prepared_parsing as pp
    monkeypatch.setattr(pp.ClassifierClient, "model_versions",
                        lambda self: {"http://classifier.invalid": "fixture-sha256-" + "0" * 64})
    manifest, jobs = prepare(store, config, run_id="run_2026-12-01", parse_run_id=None)
    assert manifest["job_count"] == 2 and {j["job_id"] for j in jobs} == {"job_1", "job_2"}
    assert json.loads(store.read_bytes("state/current.json"))["run_id"] == "run_2026-12-01"


def test_jsonl_keeps_unicode_line_separators_inside_text():
    text = "Requirements - SQL\x85- Python done"
    assert read_jsonl(jsonl([{"t": text}, {"t": "x"}])) == [{"t": text}, {"t": "x"}]


def test_a_company_that_suddenly_loses_most_jobs_is_held_not_closed(tmp_path):
    store = ObjectStore(str(tmp_path))
    day(store, "run_2026-12-01", [row(n) for n in range(10)], OK)
    day(store, "run_2026-12-02", [row(0), row(1)], OK)
    s, q = day(store, "run_2026-12-03", [row(0), row(1)], OK)
    assert s["held_companies"] == ["greenhouse:acme"] and s["change_counts"].get("closed", 0) == 0
    assert q["job_5"]["lifecycle_status"] == "stale"
    assert [c["check"] for c in s["quality"]["checks"]] == ["stale_share", "closures_held"]
    assert s["quality"]["level"] == "yellow"


def test_closure_spike_is_degraded_until_accepted(tmp_path, monkeypatch):
    from careergraph_jobs.state import StateDegraded

    store = ObjectStore(str(tmp_path))
    many = {f"greenhouse:c{n}": "ok" for n in range(40)}
    rows = [row(n, company=f"greenhouse:c{n}") for n in range(40)]
    first, _ = day(store, "run_2026-12-01", rows, many)
    assert first["quality"]["level"] == "yellow"           # first run: nothing to compare
    day(store, "run_2026-12-02", rows[:5], many)           # 35 missing: not closed yet
    with pytest.raises(StateDegraded, match="closed in one run"):
        day(store, "run_2026-12-03", rows[:5], many)       # 35 would close at once
    assert json.loads(store.read_bytes("state/current.json"))["run_id"] == "run_2026-12-02"
    with pytest.raises(StateDegraded):
        state(store, "run_2026-12-03")                     # a plain retry is still refused
    monkeypatch.setenv("CAREERGRAPH_ACCEPT_DEGRADED", "run_2026-12-03")
    state(store, "run_2026-12-03")
    assert json.loads(store.read_bytes("state/current.json"))["run_id"] == "run_2026-12-03"


def test_list_based_poll_rate_below_95_percent_is_red(tmp_path):
    from careergraph_jobs.state import StateDegraded

    store = ObjectStore(str(tmp_path))
    codes = {f"greenhouse:c{n}": "ok" for n in range(30)}
    rows = [row(n, company=f"greenhouse:c{n}") for n in range(30)]
    day(store, "run_2026-12-01", rows, codes)
    broken = {code: ("failed" if i < 25 else "ok") for i, code in enumerate(codes)}
    with pytest.raises(StateDegraded, match="of Greenhouse/Ashby/Lever/SmartRecruiters pages polled OK"):
        day(store, "run_2026-12-02", rows[25:], broken)
    report = store.read_json("runs/run_2026-12-02/report.json")
    assert report["level"] == "red" and report["line"].startswith("RED run_2026-12-02")


def test_failure_streaks_and_workday_rate_only_warn(tmp_path):
    store = ObjectStore(str(tmp_path))
    wd = {f"workday:h{n}/t/s": ("failed" if n < 5 else "ok") for n in range(10)}   # 50% Workday
    for d in range(1, 5):
        s, _ = day(store, f"run_2026-12-0{d}", [row(1)], {**OK, "greenhouse:beta": "failed", **wd})
    assert s["quality"]["level"] == "yellow"
    checks = {c["check"]: c for c in s["quality"]["checks"]}
    assert set(checks) == {"workday_poll_rate", "failing_companies"}
    assert [c["fail_streak"] for c in checks["failing_companies"]["companies"]][:1] == [4]
    health = store.read_json("state/run_2026-12-04/health.json")
    assert health["greenhouse:beta"]["fail_streak"] == 4 and health["greenhouse:acme"]["fail_streak"] == 0
