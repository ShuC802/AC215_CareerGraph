"""Job lifecycle rules: a failed fetch is never evidence that a job closed."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from careergraph_jobs import lifecycle
from careergraph_jobs.ingest import ingest, read_jsonl, validate_export
from careergraph_jobs.lifecycle import ACTIVE, CLOSED, STALE, SUSPECT
from careergraph_jobs.quality import PreprocessingDegraded
from careergraph_jobs.storage import ObjectStore
from careergraph_jobs.preprocessing import check_jds, finalize_preprocessing, screen_titles
from careergraph_jobs.source_enrichment import refresh_source_jds
from test_preprocessing import LONG_JD, export, preprocess, row

NOW = datetime(2026, 11, 28, 2, 0, tzinfo=timezone.utc)


def job(job_id: str, company: str = "Acme", status: str = "OPEN", verified: bool = True) -> dict:
    return {"job_id": job_id, "company": company, "title": "Data Scientist",
            "source_status": status, "source_verified": verified}


def checked(job_id: str, when: datetime = NOW, kind: str = "fetched") -> dict:
    return {"job_id": job_id, "check_kind": kind, "source_checked_at": when.isoformat(),
            "description_text": "JD", "content_hash": "sha256:x", "source_fields": [],
            "verification": "source_api_fields_collected"}


def prior(job_id: str, status: str = ACTIVE, *, days_since_open: int = 0, negative_runs: int = 0,
          company: str = "Acme", text_days: int | None = 0) -> dict:
    opened = (NOW - timedelta(days=days_since_open)).isoformat()
    return {"job_id": job_id, "company": company, "title": "Data Scientist", "role_family": "DS",
            "job": job(job_id, company=company),
            "status": status, "negative_runs": negative_runs, "last_open_at": opened, "status_since": opened,
            "last_good": None if text_days is None else checked(job_id, NOW - timedelta(days=text_days))}


def run(previous: dict, jobs: list[dict], *, checks: dict | None = None, unresolved: dict | None = None,
        failed: set | None = None, now: datetime = NOW) -> dict[str, dict]:
    targets = {j["job_id"] for j in jobs if j["source_status"] == "OPEN"} | set(previous)
    rows, held = lifecycle.update(previous, jobs, targets, {j["job_id"]: "DS" for j in jobs},
                                  checks or {}, unresolved or {}, failed or set(), now)
    result = {r["job_id"]: r for r in rows}
    result["_held"] = held
    return result


def failed_fetch(job_id: str) -> dict:
    return {job_id: {"job_id": job_id, "reason": "source_request_failed"}}


class DecisionRules(unittest.TestCase):
    def test_failed_fetch_never_closes_a_job(self) -> None:
        out = run({"a": prior("a")}, [job("a")], unresolved=failed_fetch("a"))
        self.assertEqual((out["a"]["status"], out["a"]["reason"]), (ACTIVE, "tracker_open"))

    def test_failed_company_poll_keeps_the_job_without_evidence(self) -> None:
        out = run({"a": prior("a", days_since_open=3)}, [job("a", verified=False)], failed={"Acme"})
        self.assertEqual((out["a"]["status"], out["a"]["reason"]), (ACTIVE, "no_evidence"))

    def test_live_official_posting_wins_over_tracker_closed(self) -> None:
        out = run({"a": prior("a")}, [job("a", status="CLOSED")], checks={"a": checked("a")})
        self.assertEqual(out["a"]["status"], ACTIVE)
        self.assertTrue(out["a"]["conflict"])

    def test_both_sources_closed_closes_at_once(self) -> None:
        decision = lifecycle.decide(prior("a"), "closed", "closed", NOW)
        self.assertEqual(decision["status"], CLOSED)

    def test_one_source_closed_needs_consecutive_runs(self) -> None:
        first = run({"a": prior("a")}, [job("a", status="CLOSED")])
        self.assertEqual(first["a"]["status"], SUSPECT)
        second = run({"a": first["a"]}, [job("a", status="CLOSED")])
        self.assertEqual(second["a"]["status"], CLOSED)

    def test_official_posting_gone_also_needs_consecutive_runs(self) -> None:
        gone = {"a": {"job_id": "a", "reason": "posting_not_current"}}
        first = run({"a": prior("a")}, [job("a")], unresolved=gone)
        self.assertEqual((first["a"]["status"], first["a"]["reason"]), (SUSPECT, "official_posting_gone"))
        self.assertEqual(run({"a": first["a"]}, [job("a")], unresolved=gone)["a"]["status"], CLOSED)

    def test_a_sighting_resets_the_count(self) -> None:
        first = run({"a": prior("a")}, [job("a", status="CLOSED")])
        back = run({"a": first["a"]}, [job("a")])
        again = run({"a": back["a"]}, [job("a", status="CLOSED")])
        self.assertEqual(again["a"]["status"], SUSPECT)

    def test_no_evidence_for_too_long_is_stale_not_closed_and_recovers(self) -> None:
        old = prior("a", days_since_open=lifecycle.MAX_UNVERIFIED_DAYS + 1, text_days=None)
        stale = run({"a": old}, [job("a", verified=False)], failed={"Acme"})
        self.assertEqual((stale["a"]["status"], stale["a"]["queue"]), (STALE, "hold"))
        back = run({"a": stale["a"]}, [job("a")], checks={"a": checked("a")})
        self.assertEqual(back["a"]["status"], ACTIVE)

    def test_closed_job_that_reopens_is_active_again(self) -> None:
        out = run({"a": prior("a", CLOSED, negative_runs=2)}, [job("a")], checks={"a": checked("a")})
        self.assertEqual((out["a"]["previous_status"], out["a"]["status"]), (CLOSED, ACTIVE))
        self.assertEqual(lifecycle.counts([out["a"]])["reopened"], 1)

    def test_job_already_closed_when_first_seen_is_not_suspect(self) -> None:
        out = run({}, [job("a", status="CLOSED")] , now=NOW)
        self.assertNotIn("a", out)  # closed jobs never seen open are not tracked
        decision = lifecycle.decide(None, "closed", "not_checked", NOW)
        self.assertEqual(decision["status"], CLOSED)

    def test_closed_jobs_are_forgotten_after_the_retention_window(self) -> None:
        old = prior("a", CLOSED, days_since_open=lifecycle.FORGET_AFTER_DAYS + 1, negative_runs=2)
        out = run({"a": old}, [], failed=set())
        self.assertIn("a", out)  # still a target: it was tracked
        aged = {**old, "status_since": (NOW - timedelta(days=lifecycle.FORGET_AFTER_DAYS + 1)).isoformat()}
        rows, _ = lifecycle.update({"a": aged}, [], set(), {}, {}, {}, set(), NOW)
        self.assertEqual(rows, [])


class MassClosure(unittest.TestCase):
    def test_company_losing_most_jobs_at_once_is_held(self) -> None:
        ids = [f"a{n}" for n in range(6)]
        previous = {i: prior(i) for i in ids} | {"b": prior("b", company="Other")}
        jobs = [job(i, status="CLOSED") for i in ids[:5]] + [job(ids[5]), job("b", "Other", "CLOSED")]
        out = run(previous, jobs)
        self.assertEqual(out["_held"], ["Acme"])
        self.assertEqual({out[i]["reason"] for i in ids[:5]}, {"mass_closure_held"})
        self.assertEqual({out[i]["status"] for i in ids[:5]}, {ACTIVE})
        self.assertEqual(out["b"]["status"], SUSPECT)  # one closure elsewhere is not held


class CarriedText(unittest.TestCase):
    def test_last_good_text_is_used_while_recent(self) -> None:
        out = run({"a": prior("a", text_days=3)}, [job("a")], unresolved=failed_fetch("a"))
        self.assertEqual((out["a"]["queue"], out["a"]["text_source"]), ("parse", "carried_forward"))

    def test_old_text_is_not_carried(self) -> None:
        old = prior("a", text_days=lifecycle.MAX_UNVERIFIED_DAYS + 1)
        out = run({"a": old}, [job("a")], unresolved=failed_fetch("a"))
        self.assertEqual((out["a"]["status"], out["a"]["queue"]), (ACTIVE, "hold"))


class QualityGate(unittest.TestCase):
    """A run where 30 single-job companies all close is degraded: not promoted, and it fails."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.store = ObjectStore(self.temporary.name)
        self.rows = [row(f"r{n}", "Data Scientist", LONG_JD, company=f"C{n}") for n in range(30)]
        self.companies = {f"C{n}": "success" for n in range(30)}

    def export_run(self, number: int, status: str) -> dict:
        export(self.store, f"tracker{number}", [{**r, "status": status} for r in self.rows], self.companies)
        return preprocess(self.store, f"tracker{number}", f"run{number}")

    def test_closure_spike_is_not_promoted_until_accepted(self) -> None:
        first = self.export_run(1, "OPEN")
        self.assertEqual(first["quality"]["status"], "warn")  # no previous run to compare
        self.assertEqual(first["lifecycle"]["parse_queue_count"], 30)
        with self.assertRaises(PreprocessingDegraded):
            self.export_run(2, "CLOSED")
        self.assertEqual(self.store.read_json("prepared/current.json")["run_id"], "run1")
        summary = self.store.read_json("runs/run2/summary.json")
        self.assertEqual(read_jsonl(self.store.read_bytes(summary["parse_queue_key"])), [])
        self.assertEqual(summary["lifecycle"]["parse_queue_count"], 0)
        self.assertEqual([c["check"] for c in summary["quality"]["checks"] if c["level"] == "degraded"],
                         ["parse_queue_drop", "closure_spike"])
        with mock.patch.dict(os.environ, {"CAREERGRAPH_ACCEPT_DEGRADED": "run2"}):
            accepted = finalize_preprocessing(self.store, "run2")  # retry: identical decisions
        self.assertEqual(accepted, summary)
        self.assertEqual(self.store.read_json("prepared/current.json")["run_id"], "run2")
        ledger = read_jsonl(self.store.read_bytes(accepted["ledger_key"]))
        self.assertEqual({r["status"] for r in ledger}, {CLOSED})


class PipelineLifecycleRegression(unittest.TestCase):
    """Exercise export -> ingest -> source checks -> actual queue -> prepared pointer."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.store = ObjectStore(self.temporary.name)
        self.registry = {}
        self.calls = []

    def execute(self, number: int, rows: list[dict], *, live_ids: set[str] | None = None,
                unavailable: bool = False, companies: dict | None = None, days: int | None = None) -> dict:
        for raw in rows:
            self.registry[raw["company"]] = {"provider": "greenhouse", "token": raw["company"].lower()}
        health = companies if companies is not None else {name: "success" for name in self.registry}
        run_id = f"run{number}"
        export(self.store, f"tracker{number}", rows, health)
        validate_export(self.store, f"tracker{number}", run_id)
        ingest(self.store, f"tracker{number}", run_id)
        screen_titles(self.store, run_id)

        def fetcher(provider, token, wanted):
            self.calls.append((number, token, wanted))
            if unavailable:
                raise OSError("Official source temporarily unavailable")
            return {key: {"content": LONG_JD + " Official."} for key in wanted
                    if live_ids is None or key in live_ids}

        refresh_source_jds(self.store, run_id, registry=self.registry, fetcher=fetcher,
                           now=NOW + timedelta(days=number - 1 if days is None else days))
        check_jds(self.store, run_id)
        return finalize_preprocessing(self.store, run_id)

    def ledger(self, summary: dict) -> dict[str, dict]:
        return {r["job_id"]: r for r in read_jsonl(self.store.read_bytes(summary["ledger_key"]))}

    def queue(self, summary: dict) -> list[dict]:
        return read_jsonl(self.store.read_bytes(summary["parse_queue_key"]))

    def test_missing_rows_keep_complete_jobs_and_queue_count_matches_artifact(self) -> None:
        rows = [row(f"r{n}", "Data Scientist", LONG_JD, company=f"C{n}") for n in range(31)]
        first = self.execute(1, rows)
        second = self.execute(2, [rows[-1]], unavailable=True)
        queue = self.queue(second)
        self.assertEqual({q["job_id"] for q in queue}, {q["job_id"] for q in self.queue(first)})
        self.assertEqual(second["lifecycle"]["parse_queue_count"], len(queue))
        self.assertEqual(len(queue), 31)
        self.assertTrue(all(q["source"]["url"] and q["role_family"] == "DS" for q in queue))
        self.assertTrue(all("Official." in q["description_text"] for q in queue))
        self.assertEqual(sum(q["lifecycle_status"] == SUSPECT for q in queue), 30)
        self.assertEqual(self.store.read_json("prepared/current.json")["run_id"], "run2")
        self.assertEqual(finalize_preprocessing(self.store, "run2"), second)

    def test_old_prepared_run_bootstraps_from_snapshot_when_job_disappears(self) -> None:
        missing = row("a", "Data Scientist", LONG_JD)
        other = row("b", "Data Analyst", LONG_JD, company="Other")
        first = self.execute(1, [missing, other])
        pointer = self.store.read_json("prepared/current.json")
        pointer.pop("ledger_key")  # Pre-patch production pointer has no ledger.
        self.store.write_json("prepared/current.json", pointer, create_only=False)
        second = self.execute(2, [other], unavailable=True)
        queue = self.queue(second)
        self.assertEqual({q["job_id"] for q in queue}, {q["job_id"] for q in self.queue(first)})
        carried = next(q for q in queue if q["source"]["source_job_id"] == "a")
        self.assertEqual(carried["company"], "Example")
        self.assertEqual(carried["role_family"], "DS")
        self.assertEqual(carried["lifecycle_status"], SUSPECT)
        self.assertEqual(self.store.read_json("prepared/current.json")["run_id"], "run2")

    def test_live_official_posting_overrides_tracker_closed_and_cache_is_bypassed(self) -> None:
        raw = row("a", "Data Scientist", LONG_JD)
        self.execute(1, [raw])
        for number in (2, 3):
            result = self.execute(number, [{**raw, "status": "CLOSED"}])
            entry = next(iter(self.ledger(result).values()))
            self.assertEqual((entry["status"], entry["ats_evidence"]), (ACTIVE, "open"))
            self.assertTrue(entry["conflict"])
            self.assertEqual(len(self.queue(result)), 1)
            self.assertEqual(self.queue(result)[0]["source_verification"], "source_api_fields_collected")
        self.assertEqual([number for number, _, _ in self.calls], [1, 2, 3])

    def test_changed_title_must_still_pass_screening_before_reusing_historical_jd(self) -> None:
        observed_titles = [
            ("[CFN] Staff Data Scientist (Credit Strategy)", "excluded_senior"),
            ("Senior Forward Deployed Data Scientist", "excluded_senior"),
            ("Contract Student Worker - Program Manager", "excluded_role"),
            ("Analytics Engineer (F/H/X) - CDI", "excluded_role"),
            ("Senior Data Scientist, Enterprise Analytics", "excluded_senior"),
            ("Machine Learning Engineer Manager", "excluded_senior"),
        ]
        for index, (title, expected_scope) in enumerate(observed_titles):
            with self.subTest(title=title):
                self.store = ObjectStore(str(Path(self.temporary.name) / f"title-{index}"))
                self.registry, self.calls = {}, []
                raw = row("a", "Data Scientist", LONG_JD)
                first = self.execute(1, [raw])
                original = next(iter(self.ledger(first).values()))
                second = self.execute(2, [{**raw, "title": title}], unavailable=True)
                entry = self.ledger(second)[original["job_id"]]
                self.assertEqual(self.queue(second), [])
                self.assertEqual(second["lifecycle"]["parse_queue_count"], 0)
                self.assertEqual(entry["title_scope"], expected_scope)
                self.assertEqual((entry["status"], entry["queue"], entry["text_source"]), (ACTIVE, "hold", None))
                self.assertEqual(entry["last_good"], original["last_good"])
                self.assertNotIn("carried_forward_text", [c["check"] for c in second["quality"]["checks"]])
                # Returning to a target title can reuse the retained official JD.
                third = self.execute(3, [raw], unavailable=True)
                self.assertEqual(len(self.queue(third)), 1)
                self.assertEqual(self.queue(third)[0]["description_text"], self.queue(first)[0]["description_text"])
                self.assertEqual(self.ledger(third)[original["job_id"]]["title_scope"], "target")

    def test_missing_posting_is_rechecked_on_later_runs_using_ledger_locator(self) -> None:
        raw = row("a", "Data Scientist", LONG_JD)
        other = row("b", "Data Analyst", LONG_JD, company="Other")
        self.execute(1, [raw, other])
        for number in (2, 3):
            result = self.execute(number, [other])
            queue = self.queue(result)
            self.assertEqual({q["source"]["source_job_id"] for q in queue}, {"a", "b"})
            entry = next(r for r in self.ledger(result).values() if r["company"] == "Example")
            self.assertEqual((entry["status"], entry["ats_evidence"]), (ACTIVE, "open"))
        self.assertEqual([number for number, token, _ in self.calls if token == "example"], [1, 2, 3])

    def test_failed_poll_interrupts_consecutive_closure_confirmations(self) -> None:
        raw = row("a", "Data Scientist", LONG_JD)
        other = row("b", "Data Analyst", LONG_JD, company="Other")
        self.execute(1, [raw, other])
        closed = [{**raw, "status": "CLOSED"}, other]
        second = self.execute(2, closed, unavailable=True)
        third = self.execute(3, closed, unavailable=True,
                             companies={"Example": "failed", "Other": "success"})
        fourth = self.execute(4, closed, unavailable=True)
        fifth = self.execute(5, closed, unavailable=True)
        states = []
        for summary in (second, third, fourth, fifth):
            entry = next(r for r in self.ledger(summary).values() if r["company"] == "Example")
            states.append((entry["status"], entry["negative_runs"]))
        self.assertEqual(states, [(SUSPECT, 1), (SUSPECT, 0), (SUSPECT, 1), (CLOSED, 2)])
        self.assertEqual({q["source"]["source_job_id"] for q in self.queue(fourth)}, {"a", "b"})
        self.assertEqual({q["source"]["source_job_id"] for q in self.queue(fifth)}, {"b"})

    def test_expired_carried_text_triggers_actual_queue_drop_and_keeps_previous_pointer(self) -> None:
        rows = [row(f"r{n}", "Data Scientist", LONG_JD, company=f"C{n}") for n in range(31)]
        self.execute(1, rows)
        second = self.execute(2, [rows[-1]], unavailable=True)
        self.assertEqual(len(self.queue(second)), 31)
        with self.assertRaises(PreprocessingDegraded):
            self.execute(3, [rows[-1]], unavailable=True, days=8)
        failed = self.store.read_json("runs/run3/summary.json")
        self.assertEqual(len(self.queue(failed)), 0)
        self.assertEqual(failed["lifecycle"]["parse_queue_count"], 0)
        self.assertIn("parse_queue_drop", [c["check"] for c in failed["quality"]["checks"]])
        self.assertEqual(self.store.read_json("prepared/current.json")["run_id"], "run2")


if __name__ == "__main__":
    unittest.main()
