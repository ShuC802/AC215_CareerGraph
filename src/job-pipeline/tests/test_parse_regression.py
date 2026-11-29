"""The shared scorer used for the MS2 / union / MS4 comparison."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("parse_regression", ROOT / "scripts/parse_regression.py")
pr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pr)


def test_selection_scores_recall_and_precision_on_marked_lines():
    gold = {"j": {1: (True, "a"), 2: (True, "b"), 3: (False, "c")}}
    result = pr.score_selection({"j": {1: True, 2: False, 3: True}}, gold)
    assert (result["recall"], result["precision"], result["missed"]) == (0.5, 0.5, 1)
    assert pr.score_selection({}, gold)["jobs"] == 0


def test_extraction_coverage_ignores_punctuation_and_case():
    hand = {"j": {"label": "x", "quotes": ["Proficiency in SQL.", "3+ years of experience"]}}
    [row] = pr.score_extraction({"j": ["proficiency in SQL", "Python"]}, hand)
    assert (row["covered"], row["missing"], row["not_in_gold"]) == (1, ["3+ years of experience"], ["Python"])


def test_level_counts_wrong_exclusions_only_for_early_career_jobs():
    meta = {"a": {"group": "core239", "label_level": "new_grad", "title": "DS", "expected_eligible": True,
                  "title_decides": False},
            "b": {"group": "extra300", "label_level": "other", "title": "Senior DS", "expected_eligible": None,
                  "title_decides": False}}
    excluded = {"recommendation_eligible": False, "reason": "required_experience_over_2", "required_min_years": 5}
    result = pr.score_level({"a": excluded, "b": dict(excluded)}, meta)
    assert result["early_wrongly_excluded"]["count"] == 1 and result["other_still_eligible"]["count"] == 0
