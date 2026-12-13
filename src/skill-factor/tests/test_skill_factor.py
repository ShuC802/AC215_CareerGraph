"""Tests for the skill co-occurrence library: the models, the splits, and the evaluation."""

from __future__ import annotations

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
)
from skill_factor.evaluate import compare_models, tune_and_fit_all  # noqa: E402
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
