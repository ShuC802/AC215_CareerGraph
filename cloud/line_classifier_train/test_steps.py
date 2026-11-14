"""Check the pipeline steps with small made-up data, without training a model.

    python -m unittest discover -s cloud/line_classifier_train -p test_steps.py -v
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import steps
from run import DATA_FILES, data_hashes


def line(line_id: str, job_id: str, split: str) -> dict:
    return {"line_id": line_id, "job_id": job_id, "split": split}


GOOD = [line("a1", "a", "train"), line("a2", "a", "train"), line("b1", "b", "test")]


def write_data(folder: Path, lines: list[dict], gold: list[str]) -> None:
    """Write the five label files. Only the two that prepare reads have content."""
    for name in DATA_FILES:
        (folder / name).write_text("", encoding="utf-8")
    (folder / "lines.jsonl").write_text("".join(json.dumps(row) + "\n" for row in lines), encoding="utf-8")
    (folder / "test_draft.csv").write_text("line_id\n" + "".join(f"{i}\n" for i in gold), encoding="utf-8")


class PrepareTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data, self.out = Path(tmp.name, "data"), Path(tmp.name, "out")
        self.data.mkdir()

    def test_good_data_writes_the_manifest(self):
        write_data(self.data, GOOD, gold=["b1"])
        manifest = steps.prepare(self.out, data=self.data)
        self.assertEqual(manifest["lines_per_split"], {"train": 2, "test": 1})
        self.assertEqual(json.loads((self.out / "manifest.json").read_text(encoding="utf-8")), manifest)

    def test_job_in_two_splits_is_rejected(self):
        write_data(self.data, GOOD + [line("a3", "a", "val")], gold=["b1"])
        with self.assertRaises(SystemExit):
            steps.prepare(self.out, data=self.data)
        self.assertFalse(self.out.exists())

    def test_human_label_outside_the_test_split_is_rejected(self):
        write_data(self.data, GOOD, gold=["a1"])
        with self.assertRaises(SystemExit):
            steps.prepare(self.out, data=self.data)
        self.assertFalse(self.out.exists())


class CheckDataTest(unittest.TestCase):
    def test_only_the_recorded_hashes_are_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp, "manifest.json")
            manifest.write_text(json.dumps({"data_sha256": data_hashes()}), encoding="utf-8")
            steps.check_data(Path(tmp))
            manifest.write_text(json.dumps({"data_sha256": {**data_hashes(), "lines.jsonl": "0"}}),
                                encoding="utf-8")
            with self.assertRaises(SystemExit):
                steps.check_data(Path(tmp))


class EvaluateTest(unittest.TestCase):
    def evaluate(self, f1: float, coverage: float = 1, min_f1: float = 0.88) -> dict:
        """Run the step with a stand-in for evaluate.py that only writes the report."""
        with tempfile.TemporaryDirectory() as tmp:
            model, out = Path(tmp, "model"), Path(tmp, "out")
            (model / "m1").mkdir(parents=True)
            (model / "m1" / "predictions.jsonl").write_text("", encoding="utf-8")

            def fake_evaluate_py(command, **_):
                result = {"f1": f1, "coverage": coverage, "precision": 0.9, "recall": 0.9}
                (out / "report.json").write_text(json.dumps({"systems": {"model: m1": result}}),
                                                 encoding="utf-8")

            with mock.patch.object(steps, "check_data"), \
                    mock.patch.object(steps.subprocess, "run", fake_evaluate_py):
                return steps.evaluate(Path(tmp), model, out, min_f1)

    def test_f1_equal_to_the_bar_passes(self):
        self.assertEqual(self.evaluate(f1=0.88)["f1"], 0.88)

    def test_f1_below_the_bar_fails(self):
        with self.assertRaises(SystemExit):
            self.evaluate(f1=0.87)

    def test_predictions_that_miss_test_lines_fail(self):
        with self.assertRaises(SystemExit):
            self.evaluate(f1=0.99, coverage=0.5)


if __name__ == "__main__":
    unittest.main()
