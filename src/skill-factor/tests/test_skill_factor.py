"""Tests for the skill co-occurrence library: the models, the splits, the evaluation, and the validation gate."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src" / "skill-factor"))

from skill_factor.data import (  # noqa: E402
    OBSERVED_ABSENT,
    OBSERVED_PRESENT,
    UNKNOWN_ENTRY,
    build_dataset,
    make_masked_instances,
    split_employers_three_way,
)
from skill_factor import __main__ as cli  # noqa: E402
from skill_factor.evaluate import candidate_grids, compare_models, tune_and_fit_all  # noqa: E402
from skill_factor.gate import MIN_EMPLOYERS, MIN_POSTINGS, as_markdown, decide, gate  # noqa: E402
from skill_factor.models import (  # noqa: E402
    CooccurrenceModel,
    FrequencyBaseline,
    SkillPredictorBundle,
    model_from_dict,
)


def _synthetic_correlated_matrix(n_jobs: int = 180, seed: int = 42) -> np.ndarray:
    """Binary skill matrix with two groups of skills that appear together: (s0,s1,s2) and (s3,s4,s5)."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n_jobs, 2))
    W = np.array(
        [[1.8, 0.0], [1.7, 0.0], [1.6, 0.0], [0.0, 1.8], [0.0, 1.7], [0.0, 1.6]],
        dtype=np.float64,
    )
    b = np.full(6, -0.3, dtype=np.float64)
    probs = expit(z @ W.T + b[None, :])
    return (rng.uniform(size=probs.shape) < probs).astype(np.int8)


def test_cooccurrence_raises_the_related_skill_above_the_unrelated_one():
    X = _synthetic_correlated_matrix(n_jobs=180, seed=99)
    model = CooccurrenceModel(tau=3.0, neg_weight=0.5).fit(X)
    obs = np.full(6, UNKNOWN_ENTRY, dtype=np.int8)
    obs[0] = OBSERVED_PRESENT  # s0 is in the first group
    probs = model.predict_proba(obs)
    assert probs[1] > probs[3]  # s1 shares a group with s0; s3 does not


def test_ternary_distinction_between_present_absent_and_unknown():
    X = _synthetic_correlated_matrix(n_jobs=180, seed=99)
    vocab = ["s0", "s1", "s2", "s3", "s4", "s5"]
    models = {
        "frequency": FrequencyBaseline(alpha=1.0).fit(X),
        "cooccurrence": CooccurrenceModel(tau=3.0, neg_weight=0.5).fit(X),
    }
    cooc = models["cooccurrence"]

    # Case 1: s0 is observed-present (1), s1 is unknown (-1) -> predict s2
    obs_unknown = np.full(6, UNKNOWN_ENTRY, dtype=np.int8)
    obs_unknown[0] = OBSERVED_PRESENT
    p_when_s1_unknown = cooc.predict_proba(obs_unknown)[2]

    # Case 2: s0 is observed-present (1), s1 is explicitly observed-absent (0) -> predict s2
    obs_absent = obs_unknown.copy()
    obs_absent[1] = OBSERVED_ABSENT
    p_when_s1_absent = cooc.predict_proba(obs_absent)[2]

    # Case 3: s0 is observed-present (1), s1 is observed-present (1) -> predict s2
    obs_present = obs_unknown.copy()
    obs_present[1] = OBSERVED_PRESENT
    p_when_s1_present = cooc.predict_proba(obs_present)[2]

    assert p_when_s1_absent < p_when_s1_unknown < p_when_s1_present

    # The frequency baseline ignores the other skills by design.
    freq = models["frequency"]
    assert freq.predict_proba(obs_absent)[2] == freq.predict_proba(obs_present)[2]

    # Round-trip serialization check
    bundle = SkillPredictorBundle(
        model_version="test-v1",
        primary_method="cooccurrence",
        vocabulary=vocab,
        models=models,
    )
    restored = SkillPredictorBundle.from_dict(bundle.to_dict())
    out_unk = restored.predict(observed_present=["s0"], observed_absent=[], unknown=["s2"])
    out_abs = restored.predict(observed_present=["s0"], observed_absent=["s1"], unknown=["s2"])
    assert out_unk["model_version"] == "test-v1"
    assert out_unk["method"] == "cooccurrence"
    assert out_abs["predictions"][0]["probability"] < out_unk["predictions"][0]["probability"]

    for m in models.values():
        m2 = model_from_dict(m.to_dict())
        np.testing.assert_allclose(m.predict_proba(obs_unknown), m2.predict_proba(obs_unknown), atol=1e-7)


def test_employer_grouped_splits_have_zero_leakage():
    ds = build_dataset(REPO, seed=7810, smoke=False)
    assert ds.total_raw_jobs == 239
    assert ds.deduplicated_jobs == 232
    assert ds.employer_count == 117

    train_emp = set(ds.train_companies)
    val_emp = set(ds.val_companies)
    test_emp = set(ds.test_companies)
    assert not (train_emp & val_emp)
    assert not (train_emp & test_emp)
    assert not (val_emp & test_emp)

    all_ids = set(ds.train_job_ids) | set(ds.val_job_ids) | set(ds.test_job_ids)
    assert len(all_ids) == 232
    assert len(ds.vocabulary) == 60   # data/aliases.json v0.6 (195 skills) recognizes more names


def test_tuning_and_comparison_run_on_the_small_dataset():
    ds = build_dataset(REPO, seed=7810, smoke=True)
    models, tuning = tune_and_fit_all(ds)
    assert set(models) == {"frequency", "cooccurrence"}

    comparison = compare_models(models, tuning, ds.test_instances, seed=ds.seed)
    assert set(comparison["methods"]) == {"frequency", "cooccurrence"}
    for m in comparison["methods"].values():
        assert m["masked_log_loss"] > 0.0
        assert 0.0 <= m["recall_at_3"] <= 1.0
    low, high = comparison["cooccurrence_vs_frequency"]["masked_log_loss_cooc_minus_freq"]["ci95"]
    assert low <= high


# ---------------------------------------------------------------- validation gate

def cross_validation(recall_ci, loss_ci, postings=232, employers=96):
    """A cross-validation result with the given paired intervals (co-occurrence minus frequency)."""
    scores = {"recall_at_3": 0.6, "masked_log_loss": 0.25}
    return {"summary": {"frequency": scores, "cooccurrence": scores},
            "cooccurrence_vs_frequency": {
                "recall_at_3_cooc_minus_freq": {"delta_b_minus_a": sum(recall_ci) / 2, "ci95": list(recall_ci),
                                                "n_employers": employers},
                "masked_log_loss_cooc_minus_freq": {"delta_b_minus_a": sum(loss_ci) / 2, "ci95": list(loss_ci)}},
            "protocol": {"deduplicated_jobs": postings, "employers": 117, "total_outer_evaluations": 15,
                         "source_sha256": {}}}


def failed(report):
    return [check["check"] for check in report["checks"] if not check["passed"]]


def test_gate_passes_only_a_model_that_ranks_better_and_is_not_worse_on_log_loss():
    better = decide(cross_validation(recall_ci=(0.04, 0.08), loss_ci=(-0.04, -0.02)))
    assert better["passed"] and failed(better) == []
    # Ranking: an interval that contains zero is not "better with 95% confidence".
    same_recall = decide(cross_validation(recall_ci=(-0.01, 0.08), loss_ci=(-0.04, -0.02)))
    assert not same_recall["passed"] and failed(same_recall) == ["recall_at_3_gain"]
    # Probabilities: no clear difference passes; clearly worse than the baseline fails.
    assert decide(cross_validation(recall_ci=(0.04, 0.08), loss_ci=(-0.01, 0.02)))["passed"]
    worse_loss = decide(cross_validation(recall_ci=(0.04, 0.08), loss_ci=(0.001, 0.02)))
    assert not worse_loss["passed"] and failed(worse_loss) == ["masked_log_loss_change"]


def test_gate_fails_on_too_little_data_or_numbers_that_could_not_be_computed():
    good = {"recall_ci": (0.04, 0.08), "loss_ci": (-0.04, -0.02)}
    assert failed(decide(cross_validation(**good, postings=MIN_POSTINGS - 1))) == ["postings"]
    assert decide(cross_validation(**good, postings=MIN_POSTINGS, employers=MIN_EMPLOYERS))["passed"]
    # One employer gives an interval of width zero: the employer floor stops it from passing.
    assert failed(decide(cross_validation((0.05, 0.05), (-0.03, -0.03), employers=1))) == ["employers"]
    unknown = decide(cross_validation((float("nan"), float("nan")), (-0.04, -0.02)))
    assert failed(unknown) == ["recall_at_3_gain"] and unknown["checks"][2]["value"] is None
    json.dumps(unknown, allow_nan=False)                      # the API can return the report as JSON
    # Postings that cannot be evaluated give a failed report with the reason, not an exception.
    broken = gate(REPO / "no-such-folder")
    assert broken["passed"] is False and broken["error"].startswith("FileNotFoundError")
    assert "could not run" in as_markdown(broken)


def test_gate_passes_on_the_repository_postings_and_the_command_reports_it(tmp_path, monkeypatch, capsys):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert cli.main(["gate", "--report", str(tmp_path / "report.json")]) == 0
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["passed"] and report["postings"] == 232 and report["folds"] == 15
    assert set(report["source_sha256"]) == {"data/jobs/job.json", "data/processed/jd_requirements.jsonl",
                                            "data/aliases.json"}
    assert "Skill model gate: PASS" in capsys.readouterr().out
    assert "| recall_at_3_gain |" in summary.read_text(encoding="utf-8")


def test_gate_command_exits_with_1_when_the_model_fails(monkeypatch, capsys):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setattr(cli, "gate", lambda repo: decide(cross_validation((-0.01, 0.08), (-0.04, -0.02))))
    assert cli.main(["gate"]) == 1
    assert "Skill model gate: FAIL" in capsys.readouterr().out


# ---------------------------------------------------------------- the case the app serves

def test_served_case_gives_the_model_only_the_listed_skills():
    matrix = np.array([[1, 1, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1]], dtype=np.int8)
    told = make_masked_instances(matrix, ["a", "b"], ["x", "y"], n_masks_per_job=4, seed=1)
    served = make_masked_instances(matrix, ["a", "b"], ["x", "y"], n_masks_per_job=4, seed=1, absent_known=False)
    assert any(np.any(case.observed == OBSERVED_ABSENT) for case in told)        # the older evaluation
    for case in served:
        assert not np.any(case.observed == OBSERVED_ABSENT)                      # never told "absent"
        assert np.any(case.observed == OBSERVED_PRESENT)                         # a case with nothing listed is dropped
        assert np.array_equal(case.ground_truth, matrix[["a", "b"].index(case.job_id)])
    assert 0 < len(served) < len(told)


def test_pos_weight_shrinks_predictions_toward_the_overall_rate():
    X = _synthetic_correlated_matrix()
    observed = np.full(X.shape[1], UNKNOWN_ENTRY, dtype=np.int8)
    observed[0] = OBSERVED_PRESENT
    full = CooccurrenceModel(pos_weight=1.0).fit(X)
    none = CooccurrenceModel(pos_weight=0.0).fit(X)
    half = CooccurrenceModel(pos_weight=0.5).fit(X)
    assert np.allclose(none.predict_proba(observed), none.prevalence_)           # weight 0: the overall rate
    lift = full.predict_proba(observed)[1] - full.prevalence_[1]                 # s1 appears with s0
    assert lift > 0 and 0 < half.predict_proba(observed)[1] - half.prevalence_[1] < lift
    assert model_from_dict(half.to_dict()).pos_weight == 0.5
    served_grid = candidate_grids(absent_known=False)["cooccurrence"]
    assert {hp["neg_weight"] for hp in served_grid} == {0.0} and len({hp["pos_weight"] for hp in served_grid}) > 1


def test_a_part_with_fraction_zero_stays_empty():
    records = [{"job_id": f"j{i}", "company": f"c{i % 7}"} for i in range(40)]
    train, val, unused = split_employers_three_way(records, seed=3, fractions=(0.8, 0.2, 0.0))
    assert unused == [] and len(train) + len(val) == 40 and train and val
