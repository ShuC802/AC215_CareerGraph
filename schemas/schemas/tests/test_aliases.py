import json
import unittest
from pathlib import Path

from aliases import ALIAS_VERSION, normalize_skill


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class SkillAliasTests(unittest.TestCase):
    def test_known_alias_and_canonical_spelling_agree(self):
        for raw in ("sklearn", "SKLearn", "scikit-learn"):
            with self.subTest(raw=raw):
                self.assertEqual(normalize_skill(raw).canonical, "scikit-learn")

    def test_original_text_is_preserved_exactly(self):
        raw = "  SKLearn\t"
        self.assertEqual(
            normalize_skill(raw).model_dump(),
            {"raw": raw, "canonical": "scikit-learn"},
        )

    def test_unknown_names_and_punctuation_keep_their_identity(self):
        for raw, canonical in (
            ("AcmeTool", "acmetool"), ("C++", "c++"), ("C#", "c#"),
            (".NET", ".net"), ("Torch", "torch"), ("PySpark", "pyspark"),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(
                    normalize_skill(raw).model_dump(),
                    {"raw": raw, "canonical": canonical},
                )

    def test_blank_names_are_rejected(self):
        for raw in ("", " \t\n"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                normalize_skill(raw)

    def test_shared_examples_keep_their_canonical_names_and_version(self):
        jd = json.loads((EXAMPLES / "jd_requirements.json").read_text())
        resume = json.loads((EXAMPLES / "resume_profile.json").read_text())
        skills = list(resume["skills_listed"])
        for evidence in resume["evidence"]:
            skills.extend(evidence["skills"])
        for requirement in jd["requirements"]:
            skills.extend(requirement["skills_any_of"] or [])
        for skill in skills:
            with self.subTest(skill=skill):
                self.assertEqual(normalize_skill(skill["raw"]).model_dump(), skill)
        self.assertEqual(ALIAS_VERSION, jd["alias_version"])
        self.assertEqual(ALIAS_VERSION, resume["alias_version"])


if __name__ == "__main__":
    unittest.main()
