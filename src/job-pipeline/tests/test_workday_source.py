"""Workday JDs are fetched by CareerGraph itself, with line breaks kept for the line classifier."""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from careergraph_jobs import source_enrichment
from careergraph_jobs.ingest import ingest, read_jsonl, validate_export
from careergraph_jobs.preprocessing import check_jds, finalize_preprocessing, screen_titles
from careergraph_jobs.source_enrichment import (
    fetch_board, refresh_source_jds, source_text, workday_detail_url,
)
from careergraph_jobs.storage import ObjectStore
from test_preprocessing import LONG_JD, export, row

SOURCE = {"provider": "workday", "token": "AcmeCareers", "host": "acme.wd5.myworkdayjobs.com",
          "tenant": "acme", "site": "AcmeCareers"}
PATH = "/job/New-York/Data-Scientist_R100"


def workday_row(requisition: str = "R100", path: str = PATH) -> dict:
    # Tracker exports the enriched Workday JD flattened onto one line.
    return {**row(requisition, "Data Scientist", "Employment type: Full time. Requirements SQL Python"),
            "company": "Acme", "provider": "workday", "source_listing_id": path}


def workday_detail() -> dict:
    return {"jobPostingInfo": {"timeType": "Full time", "jobDescription":
            "<p>About the role</p><p><b>Requirements</b></p><ul><li>SQL</li><li>Python</li></ul>"
            f"<p>{LONG_JD}</p>"}}


class WorkdaySourceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.store = ObjectStore(self.temporary.name)

    def run_preprocessing(self, rows: list[dict], fetcher) -> dict:
        export(self.store, "tracker1", rows, {"Acme": "success"})
        validate_export(self.store, "tracker1", "run1")
        ingest(self.store, "tracker1", "run1")
        screen_titles(self.store, "run1")
        source = refresh_source_jds(self.store, "run1", registry={"Acme": SOURCE}, fetcher=fetcher)
        check_jds(self.store, "run1")
        finalize_preprocessing(self.store, "run1")
        return source

    def test_workday_text_keeps_line_breaks(self) -> None:
        text, fields = source_text("workday", workday_detail())
        lines = text.splitlines()
        self.assertEqual(lines[:4], ["Employment type: Full time", "About the role", "Requirements", "SQL"])
        self.assertEqual(fields, ["jobPostingInfo.timeType", "jobPostingInfo.jobDescription"])

    def test_workday_job_is_fetched_by_listing_path_and_queued_for_parsing(self) -> None:
        calls = []

        def fetcher(provider, token, wanted, source=None):
            calls.append((provider, token, wanted, source))
            return {PATH: workday_detail()}

        summary = self.run_preprocessing([workday_row()], fetcher)
        self.assertEqual(calls, [("workday", "AcmeCareers", {PATH}, SOURCE)])
        self.assertEqual(summary["fetched_by_provider"], {"workday": 1})
        queue = read_jsonl(self.store.read_bytes("runs/run1/parse_queue.jsonl"))
        self.assertEqual(len(queue), 1)
        self.assertGreater(len(queue[0]["description_text"].splitlines()), 3)

    def test_missing_workday_posting_is_not_current(self) -> None:
        summary = self.run_preprocessing([workday_row()], lambda provider, token, wanted, source=None: {})
        self.assertEqual(summary["unresolved_by_reason"], {"posting_not_current": 1})

    def test_workday_row_without_listing_path_is_unresolved(self) -> None:
        raw = {**workday_row(), "source_listing_id": None}
        summary = self.run_preprocessing([raw], lambda *args, **kwargs: self.fail("no fetch expected"))
        self.assertEqual(summary["unresolved_by_reason"], {"missing_listing_path": 1})

    def test_detail_url_rejects_unexpected_registry_values(self) -> None:
        self.assertEqual(workday_detail_url(SOURCE, PATH),
                         "https://acme.wd5.myworkdayjobs.com/wday/cxs/acme/AcmeCareers" + PATH)
        for bad in ({**SOURCE, "host": "evil.example.com"}, {**SOURCE, "tenant": "a/b"}):
            with self.assertRaises(ValueError):
                workday_detail_url(bad, PATH)
        with self.assertRaises(ValueError):
            workday_detail_url(SOURCE, "../../admin")

    def test_workday_404_means_posting_gone(self) -> None:
        gone = HTTPError("url", 404, "Not Found", {}, io.BytesIO(b""))
        with mock.patch.object(source_enrichment, "_get_json", side_effect=gone):
            self.assertEqual(fetch_board("workday", "AcmeCareers", {PATH}, source=SOURCE), {})


if __name__ == "__main__":
    unittest.main()
