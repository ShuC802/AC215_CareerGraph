"""Offline two-export proof for the preprocessing-only path."""

from __future__ import annotations

import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from careergraph_jobs.contract import sha256
from careergraph_jobs.ingest import ingest, jsonl, read_jsonl, validate_export
from careergraph_jobs.preprocessing import check_jds, classify_title, finalize_preprocessing, screen_titles
from careergraph_jobs.storage import ObjectStore


LONG_JD = (
    "Requirements: Bachelor degree and 3 years of experience OR Master degree and "
    "2 years of experience OR PhD with no experience requirement. Work with data and Python."
)


def row(requisition: str, title: str, description: str, *, status: str = "OPEN",
        company: str = "Example") -> dict:
    return {"company": company, "provider": "workday", "requisition_id": requisition,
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
        self.assertEqual(self.store.read_json("prepared/current.json")["run_id"], "run2")
        self.assertEqual(preprocess(self.store, "tracker2", "run2"), second)
        self.assertFalse(self.store.exists("live/current.json"))
        self.assertFalse(self.store.exists("runs/run2/parse_summary.json"))

    def test_failed_poll_carries_source_without_false_closure_or_parsing(self) -> None:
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
        self.assertEqual(len(read_jsonl(self.store.read_bytes(result["parse_queue_key"]))), 1)
        self.assertEqual(read_jsonl(self.store.read_bytes(result["refetch_requests_key"])), [])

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


if __name__ == "__main__":
    unittest.main()
