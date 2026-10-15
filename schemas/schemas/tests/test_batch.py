import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from models import JDRequirements
from parse_jobs import parse_jobs


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class BatchParserTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.source = Path(self.temp.name) / "jobs.json"
        self.output = Path(self.temp.name) / "requirements.jsonl"
        self.job = json.loads((EXAMPLES / "job.json").read_text())
        example = json.loads((EXAMPLES / "jd_requirements.json").read_text())
        self.reply = SimpleNamespace(text=json.dumps({"requirements": example["requirements"]}))
        self.client = Mock()
        self.client.models.generate_content.return_value = self.reply

    def run_batch(self, records, **kwargs):
        self.source.write_text(json.dumps(records))
        parse_jobs(self.source, self.output, self.client, model="test-model", **kwargs)
        return [JDRequirements.model_validate_json(line) for line in self.output.read_text().splitlines()]

    def test_single_job_produces_valid_jsonl_without_changing_input(self):
        results = self.run_batch(self.job)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].job_id, self.job["job_id"])
        self.assertEqual(self.source.read_text(), json.dumps(self.job))
        self.client.models.generate_content.assert_called_once()

    def test_array_preserves_job_order_and_snapshot_ids(self):
        jobs = [self.job, {**self.job, "job_id": "second-job", "snapshot_id": "snap_2026-10-14"}]
        results = self.run_batch(jobs)
        self.assertEqual(
            [(r.job_id, r.snapshot_id) for r in results],
            [(j["job_id"], j["snapshot_id"]) for j in jobs],
        )
        self.assertEqual(self.client.models.generate_content.call_count, 2)

    def test_limit_caps_model_calls(self):
        results = self.run_batch([self.job, {**self.job, "job_id": "second-job"}], limit=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].job_id, self.job["job_id"])
        self.client.models.generate_content.assert_called_once()

    def test_nonpositive_limits_fail_before_model_calls(self):
        for limit in (0, -1):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                self.run_batch([self.job], limit=limit)
        self.client.models.generate_content.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_invalid_input_fails_before_model_calls_or_output(self):
        for records in ("wrong shape", [self.job, {}]):
            with self.subTest(records=records), self.assertRaises(ValueError):
                self.run_batch(records)
        self.client.models.generate_content.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_failed_second_response_does_not_leave_partial_output(self):
        self.client.models.generate_content.side_effect = [self.reply, SimpleNamespace(text="bad json")]
        with self.assertRaises(ValueError):
            self.run_batch([self.job, {**self.job, "job_id": "second-job"}])
        self.assertEqual(self.client.models.generate_content.call_count, 2)
        self.assertFalse(self.output.exists())

    def test_existing_output_is_preserved_without_model_calls(self):
        self.output.write_text("keep this previous run\n")
        with self.assertRaises(FileExistsError):
            self.run_batch(self.job)
        self.assertEqual(self.output.read_text(), "keep this previous run\n")
        self.client.models.generate_content.assert_not_called()
