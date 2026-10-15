import json
import sys
import unittest
from pathlib import Path

from aliases import ALIAS_VERSION, normalize_skill
from models import Skill


ROOT = Path(__file__).resolve().parents[3]


class SharedAliasTests(unittest.TestCase):
    def test_shared_spellings_produce_the_same_skill(self):
        for raw, canonical in (
            ("k8s", "kubernetes"), ("python3", "python"),
            ("scikit learn", "scikit-learn"), ("powerbi", "power bi"),
        ):
            with self.subTest(raw=raw):
                skill = normalize_skill(raw)
                self.assertIsInstance(skill, Skill)
                self.assertEqual(skill.raw, raw)
                self.assertEqual(skill.canonical, canonical)

    def test_related_tools_are_not_identical_skill_evidence(self):
        for first, second in (
            ("Keras", "TensorFlow"), ("GitHub", "Git"), ("GitLab", "Git"),
            ("Bash", "Linux"), ("Unix", "Linux"), ("shell scripting", "Linux"),
            ("PySpark", "Spark"), ("Spark SQL", "Spark"), ("RStudio", "R"),
            ("psql", "PostgreSQL"), ("experimentation", "A/B testing"),
            ("Docker Compose", "Docker"), ("Hugging Face", "Transformers"),
            ("Trino", "Presto"), ("statistical modeling", "statistics"),
            ("OpenAI embeddings", "OpenAI API"), ("Torch", "PyTorch"),
            ("docker-compose", "Docker"), ("online experiments", "A/B testing"),
            ("statistical analysis", "statistics"), ("scikit", "scikit-learn"),
        ):
            with self.subTest(first=first, second=second):
                self.assertNotEqual(
                    normalize_skill(first).canonical, normalize_skill(second).canonical,
                )

    def test_current_version_is_read_from_the_shared_table(self):
        table = json.loads((ROOT / "data" / "aliases.json").read_text())
        self.assertEqual(ALIAS_VERSION, table["version"])
        self.assertEqual(ALIAS_VERSION, "aliases-v0.3")

    def test_resume_and_jd_entry_points_agree_and_preserve_source(self):
        sys.path.insert(0, str(ROOT))
        self.addCleanup(sys.path.remove, str(ROOT))
        from shared.normalize import Normalizer

        shared = Normalizer()
        self.assertEqual(shared.version, ALIAS_VERSION)
        for raw in ("  SKLearn\t", "k8s", ".NET", "C++", "C#", "AcmeTool"):
            with self.subTest(raw=raw):
                self.assertEqual(shared.skill(raw), normalize_skill(raw).model_dump())
                self.assertEqual(shared.skill(raw)["raw"], raw)
        self.assertEqual(shared.canonical(".NET"), ".net")
        for raw in ("", " \t\n"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                shared.skill(raw)


if __name__ == "__main__":
    unittest.main()
