"""Offline two-export proof for the preprocessing-only path."""

from __future__ import annotations

import gzip
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from careergraph_jobs.contract import sha256
from careergraph_jobs.ingest import ingest, jsonl, read_jsonl, validate_export
from careergraph_jobs.preprocessing import check_jds, classify_title, finalize_preprocessing, screen_titles
from careergraph_jobs.source_enrichment import refresh_source_jds, source_text
from careergraph_jobs.storage import ObjectStore


LONG_JD = (
    "Requirements: Bachelor degree and 3 years of experience OR Master degree and "
    "2 years of experience OR PhD with no experience requirement. Work with data and Python. "
    "Responsibilities include building analytical datasets, documenting methods, collaborating "
    "with product teams, validating data pipelines, and presenting model results to stakeholders. "
) * 2


def row(requisition: str, title: str, description: str, *, status: str = "OPEN",
        company: str = "Example") -> dict:
    return {"company": company, "provider": "greenhouse", "requisition_id": requisition,
            "source_listing_id": f"/job/{requisition}", "title": title,
            "location": "New York", "official_url": f"https://example.com/job/{requisition}",
            "description": description, "status": status}


def export(store: ObjectStore, run_id: str, rows: list[dict], companies: dict[str, str]) -> None:
    raw = gzip.compress(jsonl(rows), mtime=0)
    key = f"exports/{run_id}/jobs.jsonl.gz"
    store.write_bytes(key, raw)
    store.write_json(f"exports/{run_id}/manifest.json", {
        "run_id": run_id, "jobs_key": key, "jobs_sha256": sha256(raw),
        "job_count": len(rows), "companies": companies,
    })


def preprocess(store: ObjectStore, tracker_run: str, run_id: str) -> dict:
    validate_export(store, tracker_run, run_id)
    ingest(store, tracker_run, run_id)
    screen_titles(store, run_id)
    jobs = read_jsonl(store.read_bytes(f"runs/{run_id}/snapshot.jsonl"))
    sources = {job["company"]: {"provider": "greenhouse", "token": job["company"].lower()}
               for job in jobs}
    postings = {(job["company"].lower(), job["source"]["source_job_id"]):
                {"content": job["description_text"]} for job in jobs if job["source_status"] == "OPEN"}

    def fetcher(provider, token, wanted):
        return {job_id: postings[(token, job_id)] for job_id in wanted
                if (token, job_id) in postings}

    refresh_source_jds(store, run_id, registry=sources, fetcher=fetcher)
    check_jds(store, run_id)
    return finalize_preprocessing(store, run_id)


class PreprocessingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.store = ObjectStore(self.temporary.name)

    def test_two_exports_create_real_diff_and_queues_without_parsing(self) -> None:
        first_rows = [
            row("a", "Data Scientist", LONG_JD),
            row("b", "Senior Data Engineer", LONG_JD),
            row("c", "Data Analyst", ""),
            row("d", "Recruiter", ""),
            row("e", "Machine Learning Engineer", "Python"),
            row("f", "Data Analyst Intern", LONG_JD, status="CLOSED"),
            row("g", "Data Engineer Intern", LONG_JD),
            row("h", "Data Scientist", LONG_JD, company="Failed"),
        ]
        export(self.store, "tracker1", first_rows, {"Example": "success", "Failed": "failed"})
        first = preprocess(self.store, "tracker1", "run1")
        self.assertEqual(first["export_job_count"], 8)
        self.assertEqual(first["export_status_counts"], {"OPEN": 7, "CLOSED": 1})
        self.assertEqual(first["export_empty_description_count"], 2)
        self.assertEqual(first["prepared_job_count"], 7)
        self.assertEqual(first["skipped_failed_poll_rows"], 1)
        self.assertEqual(first["decision_counts"], {
            "parse": 2, "refetch": 2, "excluded_senior": 1,
            "excluded_role": 1, "closed": 1,
        })
        first_queue = read_jsonl(self.store.read_bytes(first["parse_queue_key"]))
        self.assertEqual({job["title"] for job in first_queue},
                         {"Data Scientist", "Data Engineer Intern"})
        self.assertIn("Bachelor degree and 3 years", first_queue[0]["description_text"])
        requests = read_jsonl(self.store.read_bytes(first["refetch_requests_key"]))
        self.assertEqual({item["source_job_id"] for item in requests}, {"c", "e"})
        self.assertTrue(all(item["source_listing_id"] for item in requests))

        second_rows = [r.copy() for r in first_rows if r["requisition_id"] != "b"]
        next(item for item in second_rows if item["requisition_id"] == "a")["description"] = LONG_JD + " Updated."
        next(item for item in second_rows if item["requisition_id"] == "c")["description"] = LONG_JD
        export(self.store, "tracker2", second_rows, {"Example": "success", "Failed": "failed"})
        second = preprocess(self.store, "tracker2", "run2")
        self.assertEqual(second["change_counts"], {"jd_changed": 2, "unchanged": 4, "closed": 1})
        self.assertEqual(second["decision_counts"]["parse"], 3)
        self.assertEqual(second["decision_counts"]["refetch"], 1)
        self.assertEqual(second["source_reused_count"], 1)
        self.assertEqual(self.store.read_json("prepared/current.json")["run_id"], "run2")
        self.assertEqual(preprocess(self.store, "tracker2", "run2"), second)
        self.assertFalse(self.store.exists("live/current.json"))
        self.assertFalse(self.store.exists("runs/run2/parse_summary.json"))

    def test_failed_poll_carries_source_without_false_closure(self) -> None:
        original = row("a", "Data Scientist", LONG_JD)
        another = row("b", "Data Analyst", LONG_JD, company="Other")
        export(self.store, "tracker1", [original, another],
               {"Example": "success", "Other": "success"})
        preprocess(self.store, "tracker1", "run1")
        export(self.store, "tracker2", [{**original, "description": ""}, another],
               {"Example": "failed", "Other": "success"})
        result = preprocess(self.store, "tracker2", "run2")
        self.assertEqual(result["decision_counts"], {"source_unverified": 1, "parse": 1})
        self.assertEqual(result["change_counts"], {"unchanged": 2})
        # The failed company's job stays live and is parsed from its last good official text.
        queue = {job["source"]["source_job_id"]: job
                 for job in read_jsonl(self.store.read_bytes(result["parse_queue_key"]))}
        self.assertEqual(queue["a"]["source_verification"], "carried_forward")
        self.assertEqual(queue["a"]["description_text"], LONG_JD.strip())
        self.assertEqual(queue["b"]["source_verification"], "source_api_fields_collected")
        self.assertEqual(result["lifecycle"]["status_counts"], {"active": 2})
        self.assertEqual(read_jsonl(self.store.read_bytes(result["refetch_requests_key"])), [])

    def test_escaped_greenhouse_html_never_reaches_the_parse_queue(self) -> None:
        escaped = "".join(f"&lt;li&gt;&lt;strong&gt;{line}&lt;/strong&gt;&lt;/li&gt;"
                          for line in LONG_JD.split(". ") if line.strip())
        export(self.store, "tracker1", [row("a", "Data Scientist", escaped)], {"Example": "success"})
        result = preprocess(self.store, "tracker1", "run1")
        [job] = read_jsonl(self.store.read_bytes(result["parse_queue_key"]))
        self.assertNotIn("<", job["description_text"])
        self.assertNotIn("&lt;", job["description_text"])
        self.assertEqual(job["content_hash"], "sha256:" + sha256(job["description_text"]))

    def test_corrupt_export_is_rejected_before_any_snapshot(self) -> None:
        export(self.store, "tracker1", [row("a", "Data Scientist", LONG_JD)],
               {"Example": "success"})
        self.store.write_bytes("exports/tracker1/jobs.jsonl.gz", b"wrong", create_only=False)
        with self.assertRaisesRegex(ValueError, "checksum"):
            validate_export(self.store, "tracker1", "run1")
        self.assertFalse(self.store.exists("runs/run1/ingest.json"))

    def test_verified_october_titles_are_not_hard_excluded(self) -> None:
        baseline = Path(__file__).resolve().parents[3] / "data" / "jobs" / "job.json"
        jobs = json.loads(baseline.read_text(encoding="utf-8"))
        self.assertEqual(len(jobs), 239)
        excluded = [job["title"] for job in jobs if classify_title(job["title"])[0] != "target"]
        self.assertEqual(excluded, [])

    def test_lever_joins_requirements_and_additional_fields(self) -> None:
        text, fields = source_text("lever", {
            "descriptionPlain": "Role introduction.",
            "lists": [{"text": "Required Qualifications", "content": "<ul><li>Python and SQL</li></ul>"}],
            "additionalPlain": "Benefits and compensation.",
        })
        self.assertIn("Required Qualifications", text)
        self.assertIn("Python and SQL", text)
        self.assertIn("Benefits and compensation", text)
        self.assertEqual(fields, ["descriptionPlain", "lists", "additionalPlain"])

    def test_unchanged_tracker_intro_refreshes_omitted_lever_fields_after_cache_age(self) -> None:
        raw = {**row("lever-a", "Data Scientist", "Intro paragraph."), "provider": "lever"}
        registry = {"Example": {"provider": "lever", "token": "example"}}
        first_day = datetime(2026, 11, 1, tzinfo=timezone.utc)

        def source_with(requirement: str):
            return lambda provider, token, wanted: {
                "lever-a": {"descriptionPlain": raw["description"],
                            "lists": [{"text": "Requirements", "content": requirement + " " + LONG_JD}]}
            }

        export(self.store, "tracker1", [raw], {"Example": "success"})
        validate_export(self.store, "tracker1", "run1")
        ingest(self.store, "tracker1", "run1")
        screen_titles(self.store, "run1")
        first_source = refresh_source_jds(self.store, "run1", registry=registry,
                                          fetcher=source_with("Python"), now=first_day)
        check_jds(self.store, "run1")
        first = finalize_preprocessing(self.store, "run1")
        self.assertEqual(first_source["source_fetched_count"], 1)

        export(self.store, "tracker2", [raw], {"Example": "success"})
        validate_export(self.store, "tracker2", "run2")
        ingest(self.store, "tracker2", "run2")
        screen_titles(self.store, "run2")
        second_source = refresh_source_jds(self.store, "run2", registry=registry,
                                           fetcher=source_with("SQL"),
                                           now=first_day + timedelta(days=8))
        check_jds(self.store, "run2")
        second = finalize_preprocessing(self.store, "run2")
        self.assertEqual(second["change_counts"], {"unchanged": 1})
        self.assertEqual(second_source["source_fetched_count"], 1)
        first_jd = read_jsonl(self.store.read_bytes(first["parse_queue_key"]))[0]
        second_jd = read_jsonl(self.store.read_bytes(second["parse_queue_key"]))[0]
        self.assertNotEqual(first_jd["content_hash"], second_jd["content_hash"])
        self.assertIn("SQL", second_jd["description_text"])


if __name__ == "__main__":
    unittest.main()
