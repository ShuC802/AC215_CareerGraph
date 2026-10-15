import json
import unittest
from pathlib import Path

from pydantic import ValidationError

from models import Job


SCHEMAS = Path(__file__).resolve().parents[1]


class JobContractTests(unittest.TestCase):
    def setUp(self):
        self.example = json.loads((SCHEMAS / "examples/job.json").read_text())

    def test_existing_example_is_unchanged(self):
        self.assertEqual(Job.model_validate(self.example).model_dump(), self.example)

    def test_missing_first_seen_is_preserved_as_null(self):
        self.example["first_seen_at"] = None
        self.assertIsNone(Job.model_validate(self.example).first_seen_at)

    def test_first_seen_key_is_still_required(self):
        del self.example["first_seen_at"]
        with self.assertRaises(ValidationError):
            Job.model_validate(self.example)

    def test_additional_snapshot_sources_keep_their_names(self):
        for ats in ("oracle_hcm", "icims_jibe", "smartrecruiters", "phenom_html", "html"):
            with self.subTest(ats=ats):
                self.example["source"]["ats"] = ats
                self.assertEqual(Job.model_validate(self.example).source.ats, ats)

    def test_unknown_source_is_rejected(self):
        self.example["source"]["ats"] = "greenhosue"
        with self.assertRaises(ValidationError):
            Job.model_validate(self.example)

    def test_uploaded_snapshot_round_trips_without_changing_values(self):
        records = json.loads((SCHEMAS / "job.json").read_text())
        self.assertTrue(records, "The snapshot must contain jobs")
        for record in records:
            self.assertEqual(Job.model_validate(record).model_dump(), record)


if __name__ == "__main__":
    unittest.main()
