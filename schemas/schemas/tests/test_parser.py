import json
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from aliases import ALIAS_VERSION
from jd_parser import PARSER_VERSION, parse_job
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
        expected["parser_version"] = PARSER_VERSION
        expected["alias_version"] = ALIAS_VERSION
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

    def parse_clause(self, quote, **fields):
        requirement = deepcopy(self.example["requirements"][0])
        requirement.update(source_quote=quote, **fields)
        self.job.description_text = quote
        self.payload = {"requirements": [requirement]}
        return self.parse().requirements[0]

    def test_conjunction_cannot_become_skill_alternatives(self):
        cases = [
            ("Familiar with Lean Six Sigma and Continuous Improvement methodologies",
             ["Lean Six Sigma", "Continuous Improvement methodologies"]),
            ("Python and SQL for reporting or analytics.", ["Python", "SQL"]),
            ("Python and SQL or R.", ["Python", "SQL", "R"]),
            ("Python or R, SQL.", ["Python", "R", "SQL"]),
        ]
        for quote, names in cases:
            with self.subTest(quote=quote):
                result = self.parse_clause(
                    quote, priority="preferred",
                    skills_any_of=[{"raw": name, "canonical": name} for name in names],
                )
                self.assertEqual(result.status, "unresolved")
                self.assertEqual(result.source_quote, quote)
                self.assertEqual(result.priority, "preferred")
                self.assertIsNone(result.skills_any_of)
                self.assertIsNone(result.qualification_any_of)

    def test_explicit_alternatives_survive_and_inside_a_skill_name(self):
        cases = [
            ("Experience with Research and Development or SQL.", ["Research and Development", "SQL"]),
            ("Experience with Python, R, or SQL.", ["Python", "R", "SQL"]),
        ]
        for quote, names in cases:
            with self.subTest(quote=quote):
                result = self.parse_clause(
                    quote, skills_any_of=[{"raw": name, "canonical": name} for name in names],
                )
                self.assertEqual(result.status, "resolved")
                self.assertEqual([skill.raw for skill in result.skills_any_of], names)

    def test_enrollment_and_agreement_gates_stay_unresolved(self):
        cases = [
            ("You are pursuing a Master’s degree in Business, Management, Engineering, "
             "Data, or a related field, with an internship agreement.", "required"),
            ("Currently enrolled in a master's program.", "eligibility"),
            ("Master's degree with an internship agreement.", "eligibility"),
            ("Pursuing a master's degree is preferred.", "preferred"),
        ]
        for quote, priority in cases:
            with self.subTest(quote=quote):
                result = self.parse_clause(
                    quote, kind="qualification", priority=priority, skills_any_of=None,
                    qualification_any_of=[{"degree": "master", "min_years": None}],
                )
                self.assertEqual(result.status, "unresolved")
                self.assertEqual(result.priority, "preferred" if priority == "preferred" else "eligibility")
                self.assertEqual(result.source_quote, quote)
                self.assertIsNone(result.qualification_any_of)
                self.assertIsNone(result.skills_any_of)

    def test_degree_subject_constraints_cannot_become_any_degree(self):
        cases = [
            ("BS degree in Computer Science, Machine Learning, Artificial Intelligence, "
             "Information Systems, or a related engineering or quantitative field.",
             "bachelor", "required"),
            ("Bachelor's degree in Computer Science or a related field.",
             "bachelor", "eligibility"),
            ("A master's degree in Statistics is preferred.", "master", "preferred"),
        ]
        for quote, degree, priority in cases:
            with self.subTest(quote=quote):
                result = self.parse_clause(
                    quote, kind="qualification", priority=priority, skills_any_of=None,
                    qualification_any_of=[{"degree": degree, "min_years": None}],
                )
                self.assertEqual(result.status, "unresolved")
                self.assertEqual(result.kind, "qualification")
                self.assertEqual(result.priority, "preferred" if priority == "preferred" else "eligibility")
                self.assertEqual(result.source_quote, quote)
                self.assertIsNone(result.qualification_any_of)
                self.assertIsNone(result.skills_any_of)

    def test_specialized_experience_cannot_become_generic_years(self):
        cases = [
            ("Minimum 2 years of hands-on experience in data science, advanced analytics, "
             "or statistical modeling", "qualification", "required", 2),
            ("1+ years building and operating applied ML features in production systems.",
             "capability", "required", 1),
            ("2 years of production ML experience is preferred.",
             "qualification", "preferred", 2),
        ]
        for quote, kind, priority, years in cases:
            with self.subTest(quote=quote):
                result = self.parse_clause(
                    quote, kind=kind, priority=priority, skills_any_of=None,
                    qualification_any_of=[{"degree": "any", "min_years": years}],
                )
                self.assertEqual(result.status, "unresolved")
                self.assertEqual(result.kind, "qualification")
                self.assertEqual(result.priority, "preferred" if priority == "preferred" else "eligibility")
                self.assertEqual(result.source_quote, quote)
                self.assertIsNone(result.qualification_any_of)
                self.assertIsNone(result.skills_any_of)

    def test_generic_qualification_paths_keep_values_and_correct_priority(self):
        cases = [
            ("Bachelor's degree.", "qualification", "required", "bachelor", None),
            ("Minimum 2 years of experience.", "capability", "required", "any", 2),
            ("Master's degree is preferred.", "qualification", "preferred", "master", None),
        ]
        for quote, kind, priority, degree, years in cases:
            with self.subTest(quote=quote):
                result = self.parse_clause(
                    quote, kind=kind, priority=priority, skills_any_of=None,
                    qualification_any_of=[{"degree": degree, "min_years": years}],
                )
                self.assertEqual(result.status, "resolved")
                self.assertEqual(result.kind, "qualification")
                self.assertEqual(result.priority, "preferred" if priority == "preferred" else "eligibility")
                self.assertEqual(result.source_quote, quote)
                self.assertEqual(
                    [path.model_dump() for path in result.qualification_any_of],
                    [{"degree": degree, "min_years": years}],
                )
                self.assertIsNone(result.skills_any_of)

    def test_spurious_years_do_not_promote_a_capability_to_eligibility(self):
        quote = "Experience designing data pipelines."
        result = self.parse_clause(
            quote, kind="capability", priority="required", skills_any_of=None,
            qualification_any_of=[{"degree": "any", "min_years": 1}],
        )
        self.assertEqual(result.status, "unresolved")
        self.assertEqual(result.kind, "capability")
        self.assertEqual(result.priority, "required")
        self.assertEqual(result.source_quote, quote)
        self.assertIsNone(result.qualification_any_of)
        self.assertIsNone(result.skills_any_of)

    def test_split_alternatives_recombine_but_independent_skills_stay_separate(self):
        cases = [
            ("Experience with workflow automation or AI tools", ["workflow automation", "AI tools"], 1),
            ("Experience with Python, R, or SQL.", ["Python", "R", "SQL"], 1),
            ("Experience with Python and SQL.", ["Python", "SQL"], 2),
        ]
        for quote, names, count in cases:
            with self.subTest(quote=quote):
                self.job.description_text = quote
                self.payload = {"requirements": [
                    {**deepcopy(self.example["requirements"][0]),
                     "id": f"R{index}", "source_quote": quote,
                     "skills_any_of": [{"raw": name, "canonical": name}]}
                    for index, name in enumerate(names, start=1)
                ]}
                results = self.parse().requirements
                self.assertEqual(len(results), count)
                self.assertEqual([s.raw for r in results for s in r.skills_any_of], names)
                self.assertTrue(all(r.status == "resolved" for r in results))


if __name__ == "__main__":
    unittest.main()
