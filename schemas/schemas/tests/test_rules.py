"""Bounded skill-list extraction must either handle the whole JD or fall back."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from aliases import ALIAS_VERSION
from jd_parser import PARSER_VERSION, parse_job
from models import JDRequirements, Job


class SkillRuleTests(unittest.TestCase):
    def setUp(self):
        example = Path(__file__).resolve().parents[1] / "examples" / "job.json"
        self.job = Job.model_validate_json(example.read_text())
        self.client = Mock()

    def parse_rules(self, description):
        self.job.description_text = description
        self.client.models.generate_content.side_effect = AssertionError("Unexpected model call")
        result = parse_job(self.job, self.client, model="test-model")
        self.client.models.generate_content.assert_not_called()
        self.assertIsInstance(result, JDRequirements)
        self.assertEqual((result.job_id, result.snapshot_id), (self.job.job_id, self.job.snapshot_id))
        self.assertEqual((result.parser_version, result.alias_version), (PARSER_VERSION, ALIAS_VERSION))
        self.assertEqual(result.check_quotes(description), [])
        self.assertEqual([r.id for r in result.requirements], [f"R{i+1}" for i in range(len(result.requirements))])
        for requirement in result.requirements:
            self.assertEqual((requirement.kind, requirement.status, requirement.parsed_by),
                             ("skill", "resolved", "rule"))
            self.assertIsNone(requirement.qualification_any_of)
        return result.requirements

    def test_sections_aliases_and_raw_spelling_need_no_model(self):
        description = (
            "Required skills:\n- PYTHON3\n- Google   Cloud Platform\n\n"
            "Preferred skills:\n- k8s\n- Weights and Biases\n- C++\n"
        )
        requirements = self.parse_rules(description)
        expected = [
            ("PYTHON3", "python", "required", "Required skills"),
            ("Google   Cloud Platform", "gcp", "required", "Required skills"),
            ("k8s", "kubernetes", "preferred", "Preferred skills"),
            ("Weights and Biases", "weights & biases", "preferred", "Preferred skills"),
            ("C++", "c++", "preferred", "Preferred skills"),
        ]
        self.assertEqual(len(requirements), len(expected))
        for requirement, (raw, canonical, priority, section) in zip(requirements, expected):
            self.assertEqual(requirement.source_quote, raw)
            self.assertEqual(requirement.priority, priority)
            self.assertEqual(requirement.section, section)
            self.assertEqual([s.model_dump() for s in requirement.skills_any_of],
                             [{"raw": raw, "canonical": canonical}])

    def test_and_is_independent_while_or_is_one_alternative_group(self):
        requirements = self.parse_rules(
            "Required skills:\n- Python and SQL\n- PyTorch or TensorFlow\n"
            "Preferred skills:\n- R or SQL\n"
        )
        self.assertEqual(
            [(r.priority, r.source_quote, [s.raw for s in r.skills_any_of]) for r in requirements],
            [("required", "Python and SQL", ["Python"]),
             ("required", "Python and SQL", ["SQL"]),
             ("required", "PyTorch or TensorFlow", ["PyTorch", "TensorFlow"]),
             ("preferred", "R or SQL", ["R", "SQL"])],
        )

    def test_any_unhandled_content_falls_back_once_without_partial_rules(self):
        unsupported = [
            "- JAX", "- PySpark", "- not SQL", "- no SQL required",
            "- Python if needed", "- Python is optional", "- Experience with SQL",
            "- Bachelor's degree", "- Python with 2 years of experience",
            "- Python and SQL or R", "- Python or SQL and R",
            "- Python, SQL", "- Python/SQL", "- (Python or R) and SQL",
            "- Weights and Biases and SQL",
            "Work remotely.", "Responsibilities:\n- SQL", "-", "* SQL",
        ]
        descriptions = ["Required skills:\n- Python\n" + line for line in unsupported]
        descriptions += ["Python", "- Python", "Required skills:\n", "", " \n"]
        for description in descriptions:
            with self.subTest(description=description):
                self.job.description_text = description
                model_requirements = [] if not description.strip() else [{
                    "id": "R77", "priority": "required", "kind": "capability", "section": None,
                    "source_quote": description, "skills_any_of": None, "qualification_any_of": None,
                    "parsed_by": "llm", "status": "unresolved",
                }]
                client = Mock()
                client.models.generate_content.return_value = SimpleNamespace(
                    text=json.dumps({"requirements": model_requirements})
                )
                result = parse_job(self.job, client, model="test-model")
                client.models.generate_content.assert_called_once()
                self.assertEqual(client.models.generate_content.call_args.kwargs["contents"], description)
                self.assertEqual([r.model_dump() for r in result.requirements], model_requirements)
                self.assertEqual(self.job.description_text, description)


if __name__ == "__main__":
    unittest.main()
