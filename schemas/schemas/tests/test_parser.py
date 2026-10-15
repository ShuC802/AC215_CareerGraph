import json
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from aliases import ALIAS_VERSION
from jd_parser import parse_job
from models import JDRequirements, Job


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class JobParserTests(unittest.TestCase):
    def setUp(self):
        self.job = Job.model_validate_json((EXAMPLES / "job.json").read_text())
        self.example = json.loads((EXAMPLES / "jd_requirements.json").read_text())
        self.payload = {"requirements": deepcopy(self.example["requirements"])}
        self.client = Mock()

    def parse(self):
        self.client.models.generate_content.return_value = SimpleNamespace(
            text=json.dumps(self.payload)
        )
        return parse_job(self.job, self.client, model="test-model")

    def test_shared_example_keeps_quotes_and_input_provenance(self):
        result = self.parse()
        expected = deepcopy(self.example)
        for requirement in expected["requirements"]:
            requirement["parsed_by"] = "llm"
        self.assertIsInstance(result, JDRequirements)
        self.assertEqual(result.model_dump(), expected)
        self.assertEqual(result.alias_version, ALIAS_VERSION)
        self.assertEqual(result.check_quotes(self.job.description_text), [])
        self.client.models.generate_content.assert_called_once()
        call = self.client.models.generate_content.call_args.kwargs
        self.assertEqual(call["model"], "test-model")
        self.assertIn(self.job.description_text, str(call["contents"]))

    def test_required_preferred_and_eligibility_stay_distinct(self):
        self.assertEqual(
            [r.priority for r in self.parse().requirements],
            ["required", "required", "eligibility", "preferred"],
        )

    def test_qualification_alternatives_keep_degree_and_years_together(self):
        paths = self.parse().requirements[2].qualification_any_of
        self.assertEqual(
            [(p.degree, p.min_years) for p in paths],
            [("bachelor", 3), ("master", 1)],
        )

    def test_aliases_override_model_spelling_and_preserve_raw(self):
        quote = "Experience with SKLearn."
        self.job.description_text += "\n" + quote
        requirement = self.payload["requirements"][0]
        requirement["source_quote"] = quote
        requirement["skills_any_of"] = [{"raw": "SKLearn", "canonical": "wrong"}]
        skill = self.parse().requirements[0].skills_any_of[0]
        self.assertEqual(skill.model_dump(), {"raw": "SKLearn", "canonical": "scikit-learn"})

    def test_unresolved_requirement_does_not_invent_structured_fields(self):
        requirement = self.payload["requirements"][2]
        requirement.update(status="unresolved", qualification_any_of=None)
        result = self.parse().requirements[2]
        self.assertEqual(result.status, "unresolved")
        self.assertEqual(result.source_quote, requirement["source_quote"])
        self.assertIsNone(result.qualification_any_of)
        self.assertIsNone(result.skills_any_of)

    def test_rejects_changed_or_blank_source_quotes(self):
        for quote in ("Python is required.", "", " \t"):
            with self.subTest(quote=quote), self.assertRaises(ValueError):
                self.payload["requirements"][0]["source_quote"] = quote
                self.parse()

    def test_rejects_skill_names_missing_from_their_source_quote(self):
        self.payload["requirements"][0]["skills_any_of"][0]["raw"] = "Kubernetes"
        with self.assertRaises(ValueError):
            self.parse()

    def test_rejects_invalid_json_or_response_shapes(self):
        for text in (None, "", "not json", "[]", "{}", '{"requirements": "wrong"}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.client.models.generate_content.return_value = SimpleNamespace(text=text)
                parse_job(self.job, self.client, model="test-model")

    def test_rejects_invalid_requirements_using_existing_contract(self):
        original = deepcopy(self.payload["requirements"][0])
        for change in (
            {"priority": "optional"}, {"skills_any_of": None},
            {"id": "invented"}, {"unexpected": True},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.payload["requirements"][0] = {**original, **change}
                self.parse()
        self.payload["requirements"][0] = original
        del self.payload["requirements"][0]["section"]
        with self.assertRaises(ValueError):
            self.parse()

    def test_rejects_duplicate_requirement_ids(self):
        self.payload["requirements"][1]["id"] = "R1"
        with self.assertRaises(ValueError):
            self.parse()

    def test_model_cannot_replace_input_identity_or_add_output_fields(self):
        for key, value in (("job_id", "another-job"), ("commentary", "extra")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.payload[key] = value
                self.parse()
            del self.payload[key]


if __name__ == "__main__":
    unittest.main()
