"""Unit and integration tests for skill-factor models, splits, and CLI stages."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import check_grad, minimize
from scipy.special import expit

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src" / "skill-factor"))
sys.path.insert(0, str(REPO / "src" / "job-pipeline"))

from careergraph_jobs.storage import ObjectStore  # noqa: E402
from skill_factor.cli import run_evaluate, run_preprocess, run_train  # noqa: E402
from skill_factor.data import (  # noqa: E402
    OBSERVED_ABSENT,
    OBSERVED_PRESENT,
    UNKNOWN_ENTRY,
    build_dataset,
)
from skill_factor.models import (  # noqa: E402
    CooccurrenceBaseline,
    FrequencyBaseline,
    PointEstimateFactorModel,
    SkillPredictorBundle,
    VariationalEMFactorModel,
    jj_lambda,
    model_from_dict,
)


def _synthetic_correlated_matrix(n_jobs: int = 180, seed: int = 42) -> np.ndarray:
    """Two-factor binary skill matrix: factor 1=(s0,s1,s2), factor 2=(s3,s4,s5)."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n_jobs, 2))
    W = np.array(
        [[1.8, 0.0], [1.7, 0.0], [1.6, 0.0], [0.0, 1.8], [0.0, 1.7], [0.0, 1.6]],
        dtype=np.float64,
    )
    b = np.full(6, -0.3, dtype=np.float64)
    probs = expit(z @ W.T + b[None, :])
    return (rng.uniform(size=probs.shape) < probs).astype(np.int8)


def test_analytic_gradients_match_finite_differences():
    rng = np.random.default_rng(7)
    N, D, K = 6, 5, 2
    X = rng.integers(0, 2, size=(N, D), dtype=np.int8)
    mask = rng.uniform(size=(N, D)) > 0.25
    X_float = (X == 1).astype(np.float64)

    theta = rng.normal(scale=0.3, size=N * K + D * K + D)
    err_map = check_grad(
        lambda th: PointEstimateFactorModel.map_objective_and_grad(th, X_float, mask, K, 0.7)[0],
        lambda th: PointEstimateFactorModel.map_objective_and_grad(th, X_float, mask, K, 0.7)[1],
        theta,
    )
    assert err_map < 1e-6

    mu = rng.normal(scale=0.4, size=(N, K))
    A = rng.normal(scale=0.3, size=(N, K, K))
    Sigma = np.eye(K)[None, :, :] + np.einsum("ikl,iml->ikm", A, A)
    xi = np.abs(rng.normal(loc=1.0, scale=0.3, size=(N, D))) + 0.05
    lam_masked = np.where(mask, jj_lambda(xi), 0.0)
    wb = rng.normal(scale=0.3, size=D * K + D)
    err_vem = check_grad(
        lambda v: VariationalEMFactorModel.m_step_objective_and_grad(
            v, X_float, mask, mu, Sigma, lam_masked, K, 0.7
        )[0],
        lambda v: VariationalEMFactorModel.m_step_objective_and_grad(
            v, X_float, mask, mu, Sigma, lam_masked, K, 0.7
        )[1],
        wb,
    )
    assert err_vem < 1e-6


def test_variational_em_penalized_elbo_is_monotonic():
    X = _synthetic_correlated_matrix(n_jobs=60, seed=11)
    vem = VariationalEMFactorModel(n_factors=2, reg_loading=0.5, max_iter=20, tol=1e-9, seed=11).fit(X)
    elbos = [row["penalized_elbo"] for row in vem.history_]
    assert len(elbos) >= 3
    for prev, cur in zip(elbos, elbos[1:]):
        assert cur >= prev - 1e-8


def test_newton_factor_inference_matches_lbfgs():
    X = _synthetic_correlated_matrix(n_jobs=50, seed=21)
    pe = PointEstimateFactorModel(n_factors=3, reg_loading=0.5, seed=21).fit(X)
    obs = np.array([1, UNKNOWN_ENTRY, 0, UNKNOWN_ENTRY, 1, UNKNOWN_ENTRY], dtype=np.int8)
    z_newton = pe.infer_factors(obs)

    vis = obs != UNKNOWN_ENTRY
    W_v, b_v = pe.W_[vis], pe.b_[vis]
    x_v = (obs[vis] == 1).astype(np.float64)
    res = minimize(
        lambda z: float(np.sum(np.logaddexp(0.0, W_v @ z + b_v) - x_v * (W_v @ z + b_v)) + 0.5 * np.dot(z, z)),
        np.zeros(3),
        method="L-BFGS-B",
        options={"ftol": 1e-12, "gtol": 1e-10},
    )
    np.testing.assert_allclose(z_newton, res.x, atol=1e-5)


def test_ternary_distinction_between_present_absent_and_unknown():
    X = _synthetic_correlated_matrix(n_jobs=180, seed=99)
    vocab = ["s0", "s1", "s2", "s3", "s4", "s5"]
    models = {
        "frequency": FrequencyBaseline(alpha=1.0).fit(X),
        "cooccurrence": CooccurrenceBaseline(tau=3.0, neg_weight=0.5).fit(X),
        "point_estimate": PointEstimateFactorModel(n_factors=2, reg_loading=5.0, seed=99).fit(X),
        "variational_em": VariationalEMFactorModel(n_factors=2, reg_loading=1.0, seed=99).fit(X),
    }

    for method in ("cooccurrence", "point_estimate", "variational_em"):
        m = models[method]
        # Case 1: s0 is observed-present (1), s1 is unknown (-1) -> predict s2
        obs_unknown = np.full(6, UNKNOWN_ENTRY, dtype=np.int8)
        obs_unknown[0] = OBSERVED_PRESENT
        p_when_s1_unknown = m.predict_proba(obs_unknown)[2]

        # Case 2: s0 is observed-present (1), s1 is explicitly observed-absent (0) -> predict s2
        obs_absent = obs_unknown.copy()
        obs_absent[1] = OBSERVED_ABSENT
        p_when_s1_absent = m.predict_proba(obs_absent)[2]

        # Case 3: s0 is observed-present (1), s1 is observed-present (1) -> predict s2
        obs_present = obs_unknown.copy()
        obs_present[1] = OBSERVED_PRESENT
        p_when_s1_present = m.predict_proba(obs_present)[2]

        assert p_when_s1_absent < p_when_s1_unknown < p_when_s1_present, (
            method, p_when_s1_absent, p_when_s1_unknown, p_when_s1_present
        )

    # Round-trip serialization check
    bundle = SkillPredictorBundle(
        model_version="test-v1",
        primary_method="point_estimate",
        vocabulary=vocab,
        models=models,
    )
    restored = SkillPredictorBundle.from_dict(bundle.to_dict())
    out_unk = restored.predict(observed_present=["s0"], observed_absent=[], unknown=["s2"], method="variational_em")
    out_abs = restored.predict(observed_present=["s0"], observed_absent=["s1"], unknown=["s2"], method="variational_em")
    assert out_unk["model_version"] == "test-v1"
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
    assert len(ds.vocabulary) > 16  # Ensures candidate K=16 is strictly sub-full-rank


def test_cli_preprocess_train_evaluate_smoke_roundtrip(tmp_path):
    store = ObjectStore(str(tmp_path / "artifact_store"))
    run_id = "unit-smoke-001"

    meta = run_preprocess(store, run_id, repo_root=REPO, seed=7810, smoke=True)
    assert meta["smoke"] is True
    assert store.exists(f"runs/{run_id}/preprocessed/prepared_dataset.json")

    manifest = run_train(
        store,
        run_id,
        source_commit="deadbeef",
        vertex_job_id="vertex-custom-123",
        pipeline_job_id="vertex-pipe-456",
    )
    assert manifest["cloud_ml_job_id"] == "vertex-custom-123"
    assert manifest["vertex_pipeline_job_id"] == "vertex-pipe-456"
    assert store.exists(f"runs/{run_id}/trained/skill_factor_bundle.json")

    report = run_evaluate(store, run_id, repo_root=REPO)
    assert report["cloud_ml_job_id"] == "vertex-custom-123"
    methods = report["single_split_comparison"]["methods"]
    assert set(methods.keys()) == {"frequency", "cooccurrence", "point_estimate", "variational_em"}
    for m in methods.values():
        assert m["masked_log_loss"] > 0.0
        assert 0.0 <= m["recall_at_3"] <= 1.0
    assert store.exists(f"runs/{run_id}/evaluated/comparison_summary.md")


def test_vertex_pipeline_spec_compiles_cleanly(tmp_path, monkeypatch):
    import pytest

    pytest.importorskip("kfp")
    monkeypatch.setenv(
        "SKILL_FACTOR_IMAGE",
        "us-central1-docker.pkg.dev/ap-215/ms3/skill-factor-train:test",
    )
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "skill_factor_pipeline_mod",
        REPO / "cloud" / "skill_factor_pipeline.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    out_yaml = tmp_path / "skill_factor_pipeline.yaml"
    rc = mod.main_args if hasattr(mod, "main_args") else None  # noqa: F841
    from kfp import compiler

    compiler.Compiler().compile(pipeline_func=mod.skill_factor_pipeline, package_path=str(out_yaml))
    text = out_yaml.read_text(encoding="utf-8")
    assert "careergraph-skill-factor-pipeline" in text
    assert "preprocess-skill-matrix-component" in text
    assert "train-skill-factor-component" in text
    assert "evaluate-skill-factor-component" in text
