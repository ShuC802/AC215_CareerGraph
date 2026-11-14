"""Shared held-out evaluation, comparable hyperparameter tuning, and paired comparison."""

from __future__ import annotations

import json
import time
import tracemalloc
from collections import defaultdict
from typing import Any

import numpy as np

from .data import (
    MaskedEvalInstance,
    OBSERVED_PRESENT,
    PreparedDataset,
    UNKNOWN_ENTRY,
    load_deduplicated_records,
    make_masked_instances,
    records_to_matrix,
    select_vocabulary_from_train,
    split_employers_kfold,
    split_employers_three_way,
)
from .models import (
    AnySkillModel,
    CooccurrenceBaseline,
    FrequencyBaseline,
    PROB_EPS,
    PointEstimateFactorModel,
    VariationalEMFactorModel,
)


def measure_fit(factory_fn) -> tuple[AnySkillModel, float, float]:
    """Fit a model while measuring wall-clock seconds and peak Python memory allocation (KiB)."""
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        model = factory_fn()
        elapsed = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return model, float(elapsed), float(peak_bytes / 1024.0)


def evaluate_model(
    model: AnySkillModel,
    instances: list[MaskedEvalInstance],
    *,
    measure_single_latency: bool = True,
) -> dict[str, Any]:
    """Evaluate a frozen model on masked unseen-posting instances."""
    if not instances:
        raise ValueError("Cannot evaluate on empty instance list")

    by_job_ll: dict[str, list[float]] = defaultdict(list)
    by_job_brier: dict[str, list[float]] = defaultdict(list)
    by_job_rec3: dict[str, list[float]] = defaultdict(list)
    job_company: dict[str, str] = {}

    total_masked_entries = 0
    sum_nll_entries = 0.0
    latencies_ms: list[float] = []

    for inst in instances:
        job_company[inst.job_id] = inst.company
        t0 = time.perf_counter()
        probs = np.clip(model.predict_proba(inst.observed), PROB_EPS, 1.0 - PROB_EPS)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if measure_single_latency:
            latencies_ms.append(dt_ms)

        masked_idx = np.flatnonzero(inst.observed == UNKNOWN_ENTRY)
        y_true = (inst.ground_truth[masked_idx] == OBSERVED_PRESENT).astype(np.float64)
        p_mask = probs[masked_idx]

        nll_vec = -(y_true * np.log(p_mask) + (1.0 - y_true) * np.log(1.0 - p_mask))
        brier_vec = (p_mask - y_true) ** 2

        by_job_ll[inst.job_id].append(float(np.mean(nll_vec)))
        by_job_brier[inst.job_id].append(float(np.mean(brier_vec)))
        total_masked_entries += int(masked_idx.size)
        sum_nll_entries += float(np.sum(nll_vec))

        n_pos_masked = int(np.sum(y_true))
        if n_pos_masked >= 1:
            # Deterministic tie-breaking by skill index
            order = np.lexsort((masked_idx, -p_mask))
            top3 = order[: min(3, len(order))]
            hits = float(np.sum(y_true[top3]))
            by_job_rec3[inst.job_id].append(hits / float(n_pos_masked))

    per_job_ll = {jid: float(np.mean(vals)) for jid, vals in by_job_ll.items()}
    per_job_brier = {jid: float(np.mean(vals)) for jid, vals in by_job_brier.items()}
    per_job_rec3 = {jid: float(np.mean(vals)) for jid, vals in by_job_rec3.items()}

    ckpt_bytes = len(json.dumps(model.to_dict()).encode("utf-8"))

    return {
        "masked_log_loss": float(np.mean(list(per_job_ll.values()))),
        "masked_log_loss_micro": float(sum_nll_entries / max(1, total_masked_entries)),
        "recall_at_3": float(np.mean(list(per_job_rec3.values()))) if per_job_rec3 else 0.0,
        "brier_score": float(np.mean(list(per_job_brier.values()))),
        "n_eval_jobs": len(per_job_ll),
        "n_recall_eligible_jobs": len(per_job_rec3),
        "n_eval_instances": len(instances),
        "total_masked_entries": total_masked_entries,
        "pred_latency_ms_mean": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
        "pred_latency_ms_p95": float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0,
        "checkpoint_bytes": ckpt_bytes,
        "checkpoint_kib": round(ckpt_bytes / 1024.0, 3),
        "_per_job": {
            "company": job_company,
            "masked_log_loss": per_job_ll,
            "recall_at_3": per_job_rec3,
        },
    }


def _strip_private(metrics: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in metrics.items() if not k.startswith("_")}


def candidate_grids(smoke: bool = False) -> dict[str, list[dict[str, Any]]]:
    if smoke:
        dims = [2, 4]
        regs = [1.0, 10.0]
        taus = [5.0, 10.0]
        neg_w = [0.0, 0.25]
        alphas = [0.5, 1.0]
    else:
        dims = [2, 4, 8, 16]
        regs = [0.3, 2.0, 10.0, 40.0]
        taus = [2.0, 5.0, 10.0, 20.0]
        neg_w = [0.0, 0.25, 0.5, 1.0]
        alphas = [0.25, 0.5, 1.0, 2.0]

    return {
        "frequency": [{"alpha": a} for a in alphas],
        "cooccurrence": [{"tau": t, "neg_weight": nw, "alpha": 1.0} for t in taus for nw in neg_w],
        "point_estimate": [{"n_factors": k, "reg_loading": r} for k in dims for r in regs],
        "variational_em": [{"n_factors": k, "reg_loading": r} for k in dims for r in regs],
    }


def _build_model(method: str, hp: dict[str, Any], seed: int, smoke: bool) -> AnySkillModel:
    if method == "frequency":
        return FrequencyBaseline(alpha=float(hp["alpha"]))
    if method == "cooccurrence":
        return CooccurrenceBaseline(
            tau=float(hp["tau"]),
            neg_weight=float(hp["neg_weight"]),
            alpha=float(hp.get("alpha", 1.0)),
        )
    if method == "point_estimate":
        return PointEstimateFactorModel(
            n_factors=int(hp["n_factors"]),
            reg_loading=float(hp["reg_loading"]),
            max_iter=80 if smoke else 250,
            seed=seed,
        )
    if method == "variational_em":
        return VariationalEMFactorModel(
            n_factors=int(hp["n_factors"]),
            reg_loading=float(hp["reg_loading"]),
            max_iter=25 if smoke else 80,
            e_steps=3 if smoke else 5,
            m_max_iter=25 if smoke else 60,
            seed=seed,
        )
    raise ValueError(f"Unknown method: {method}")


def tune_and_fit_all(
    ds: PreparedDataset,
) -> tuple[dict[str, AnySkillModel], dict[str, Any]]:
    """Tune all 4 methods on ds.val_instances using comparable grids, keeping models frozen from ds.train_matrix."""
    grids = candidate_grids(smoke=ds.smoke)
    max_k = len(ds.vocabulary) - 1

    best_models: dict[str, AnySkillModel] = {}
    tuning_records: dict[str, Any] = {}

    for method in ("frequency", "cooccurrence", "point_estimate", "variational_em"):
        trials: list[dict[str, Any]] = []
        best_val_ll = float("inf")
        best_model: AnySkillModel | None = None
        best_trial: dict[str, Any] | None = None
        total_tune_sec = 0.0

        for hp in grids[method]:
            eff_hp = dict(hp)
            if "n_factors" in eff_hp and eff_hp["n_factors"] > max_k:
                continue

            model, fit_sec, peak_kib = measure_fit(
                lambda m=method, h=eff_hp: _build_model(m, h, ds.seed, ds.smoke).fit(ds.train_matrix)
            )
            total_tune_sec += fit_sec
            val_metrics = evaluate_model(model, ds.val_instances, measure_single_latency=False)
            trial_summary = {
                "hyperparameters": eff_hp,
                "val_masked_log_loss": val_metrics["masked_log_loss"],
                "val_recall_at_3": val_metrics["recall_at_3"],
                "val_brier_score": val_metrics["brier_score"],
                "train_time_sec": fit_sec,
                "peak_train_memory_kib": peak_kib,
                "n_steps": len(model.history_),
            }
            trials.append(trial_summary)
            if val_metrics["masked_log_loss"] < best_val_ll:
                best_val_ll = val_metrics["masked_log_loss"]
                best_model = model
                best_trial = trial_summary

        assert best_model is not None and best_trial is not None
        best_models[method] = best_model
        tuning_records[method] = {
            "candidate_count": len(trials),
            "selected_hyperparameters": best_trial["hyperparameters"],
            "selected_val_masked_log_loss": best_trial["val_masked_log_loss"],
            "selected_val_recall_at_3": best_trial["val_recall_at_3"],
            "selected_train_time_sec": best_trial["train_time_sec"],
            "selected_peak_train_memory_kib": best_trial["peak_train_memory_kib"],
            "total_tuning_time_sec": total_tune_sec,
            "history": best_model.history_,
            "trials": trials,
        }

    return best_models, tuning_records


def _paired_employer_bootstrap(
    per_job_a: dict[str, float],
    per_job_b: dict[str, float],
    job_company: dict[str, str],
    *,
    n_boot: int = 2000,
    seed: int = 7810,
) -> dict[str, Any]:
    """Paired cluster bootstrap over employers for (B - A)."""
    common_jobs = sorted(set(per_job_a) & set(per_job_b))
    if not common_jobs:
        return {"delta_b_minus_a": 0.0, "ci95": [0.0, 0.0], "n_jobs": 0, "n_employers": 0}

    diffs_by_company: dict[str, list[float]] = defaultdict(list)
    raw_diffs = []
    for jid in common_jobs:
        d = per_job_b[jid] - per_job_a[jid]
        raw_diffs.append(d)
        diffs_by_company[job_company[jid]].append(d)

    observed_delta = float(np.mean(raw_diffs))
    companies = sorted(diffs_by_company.keys())
    if len(companies) < 2:
        return {
            "delta_b_minus_a": observed_delta,
            "ci95": [observed_delta, observed_delta],
            "n_jobs": len(common_jobs),
            "n_employers": len(companies),
        }

    comp_arrays = [np.asarray(diffs_by_company[c], dtype=np.float64) for c in companies]
    comp_sums = np.array([float(np.sum(a)) for a in comp_arrays], dtype=np.float64)
    comp_counts = np.array([float(len(a)) for a in comp_arrays], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(companies), size=(n_boot, len(companies)))
    boot_sums = np.sum(comp_sums[idx], axis=1)
    boot_counts = np.maximum(1.0, np.sum(comp_counts[idx], axis=1))
    boot_means = boot_sums / boot_counts
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "delta_b_minus_a": observed_delta,
        "ci95": [float(lo), float(hi)],
        "n_jobs": len(common_jobs),
        "n_employers": len(companies),
    }


def compare_models(
    models: dict[str, AnySkillModel],
    tuning_records: dict[str, Any],
    test_instances: list[MaskedEvalInstance],
    *,
    seed: int = 7810,
) -> dict[str, Any]:
    """Evaluate all frozen models on held-out unseen test instances and summarize tradeoffs."""
    raw_evals: dict[str, dict[str, Any]] = {}
    summary_by_method: dict[str, dict[str, Any]] = {}

    for method, model in models.items():
        ev = evaluate_model(model, test_instances, measure_single_latency=True)
        raw_evals[method] = ev
        tune = tuning_records[method]
        summary_by_method[method] = {
            **_strip_private(ev),
            "selected_hyperparameters": tune["selected_hyperparameters"],
            "val_masked_log_loss": tune["selected_val_masked_log_loss"],
            "val_recall_at_3": tune["selected_val_recall_at_3"],
            "train_time_sec": tune["selected_train_time_sec"],
            "total_tuning_time_sec": tune["total_tuning_time_sec"],
            "peak_train_memory_kib": tune["selected_peak_train_memory_kib"],
        }

    pe_job = raw_evals["point_estimate"]["_per_job"]
    vem_job = raw_evals["variational_em"]["_per_job"]

    ll_diff = _paired_employer_bootstrap(
        pe_job["masked_log_loss"],
        vem_job["masked_log_loss"],
        pe_job["company"],
        seed=seed,
    )
    rec_diff = _paired_employer_bootstrap(
        pe_job["recall_at_3"],
        vem_job["recall_at_3"],
        pe_job["company"],
        seed=seed + 1,
    )

    pe_summary = summary_by_method["point_estimate"]
    vem_summary = summary_by_method["variational_em"]
    train_speed_ratio = vem_summary["train_time_sec"] / max(1e-9, pe_summary["train_time_sec"])
    latency_ratio = vem_summary["pred_latency_ms_mean"] / max(1e-9, pe_summary["pred_latency_ms_mean"])
    mem_ratio = vem_summary["peak_train_memory_kib"] / max(1e-9, pe_summary["peak_train_memory_kib"])

    # Justified only if Variational EM meaningfully improves log loss (ci95 upper < 0 and >=0.005 nats gain)
    # or Recall@3 without degrading calibration.
    ll_gain = pe_summary["masked_log_loss"] - vem_summary["masked_log_loss"]
    ll_sig = ll_diff["ci95"][1] < 0.0 and ll_gain >= 0.005
    rec_gain = vem_summary["recall_at_3"] - pe_summary["recall_at_3"]
    rec_sig = rec_diff["ci95"][0] > 0.0 and rec_gain >= 0.02
    justified = bool(ll_sig or (rec_sig and ll_gain >= -0.002))

    return {
        "methods": summary_by_method,
        "variational_vs_point_estimate": {
            "masked_log_loss_vem_minus_map": ll_diff,
            "recall_at_3_vem_minus_map": rec_diff,
            "train_time_ratio_vem_over_map": float(train_speed_ratio),
            "pred_latency_ratio_vem_over_map": float(latency_ratio),
            "peak_memory_ratio_vem_over_map": float(mem_ratio),
            "variational_cost_justified": justified,
        },
    }


def run_cross_validated_comparison(
    repo_root,
    *,
    seeds: tuple[int, ...] = (7810, 215, 42),
    n_folds: int = 5,
    min_train_mentions: int = 6,
    mask_fraction: float = 0.5,
    n_masks_per_job: int = 3,
) -> dict[str, Any]:
    """Multi-seed employer-grouped 5-fold CV for statistical power across all 232 unique postings."""
    records, patterns, source_hashes = load_deduplicated_records(repo_root, smoke=False, seed=seeds[0])
    candidate_skills = sorted(patterns.keys())
    methods = ("frequency", "cooccurrence", "point_estimate", "variational_em")
    grids = candidate_grids(smoke=False)

    fold_summaries: list[dict[str, Any]] = []
    pooled_ll: dict[str, dict[str, list[float]]] = {m: defaultdict(list) for m in methods}
    pooled_rec: dict[str, dict[str, list[float]]] = {m: defaultdict(list) for m in methods}
    job_company = {r["job_id"]: r["company"] for r in records}

    train_times: dict[str, list[float]] = {m: [] for m in methods}
    latencies: dict[str, list[float]] = {m: [] for m in methods}
    memories: dict[str, list[float]] = {m: [] for m in methods}

    for seed in seeds:
        folds = split_employers_kfold(records, n_folds=n_folds, seed=seed)
        for fold_idx in range(n_folds):
            test_recs = folds[fold_idx]
            dev_recs = [r for idx, f in enumerate(folds) if idx != fold_idx for r in f]
            # Employer-grouped inner split (80% inner train, 20% inner val)
            in_train, in_val, _ = split_employers_three_way(
                dev_recs, seed=seed * 31 + fold_idx, fractions=(0.80, 0.20, 0.0)
            )
            if not in_val:
                in_train, in_val = dev_recs[:-15], dev_recs[-15:]

            vocab = select_vocabulary_from_train(dev_recs, candidate_skills, min_mentions=min_train_mentions)
            in_train_mat = records_to_matrix(in_train, vocab)
            in_val_mat = records_to_matrix(in_val, vocab)
            in_val_inst = make_masked_instances(
                in_val_mat,
                [r["job_id"] for r in in_val],
                [r["company"] for r in in_val],
                mask_fraction=mask_fraction,
                n_masks_per_job=2,
                seed=seed + fold_idx + 500,
            )

            dev_mat = records_to_matrix(dev_recs, vocab)
            test_mat = records_to_matrix(test_recs, vocab)
            test_inst = make_masked_instances(
                test_mat,
                [r["job_id"] for r in test_recs],
                [r["company"] for r in test_recs],
                mask_fraction=mask_fraction,
                n_masks_per_job=n_masks_per_job,
                seed=seed + fold_idx + 900,
            )

            fold_row: dict[str, Any] = {"seed": seed, "fold": fold_idx, "vocab_size": len(vocab), "methods": {}}
            max_k = len(vocab) - 1
            for method in methods:
                best_hp = None
                best_vll = float("inf")
                for hp in grids[method]:
                    if "n_factors" in hp and hp["n_factors"] > max_k:
                        continue
                    cand = _build_model(method, hp, seed, smoke=False).fit(in_train_mat)
                    v_ev = evaluate_model(cand, in_val_inst, measure_single_latency=False)
                    if v_ev["masked_log_loss"] < best_vll:
                        best_vll = v_ev["masked_log_loss"]
                        best_hp = dict(hp)
                assert best_hp is not None
                # Refit selected hyperparameters on full dev fold before evaluating outer test fold once
                fitted, f_sec, peak_kib = measure_fit(
                    lambda m=method, h=best_hp, s=seed: _build_model(m, h, s, smoke=False).fit(dev_mat)
                )
                t_ev = evaluate_model(fitted, test_inst, measure_single_latency=True)
                train_times[method].append(f_sec)
                latencies[method].append(t_ev["pred_latency_ms_mean"])
                memories[method].append(peak_kib)

                for jid, val in t_ev["_per_job"]["masked_log_loss"].items():
                    pooled_ll[method][jid].append(val)
                for jid, val in t_ev["_per_job"]["recall_at_3"].items():
                    pooled_rec[method][jid].append(val)

                fold_row["methods"][method] = {
                    "selected_hyperparameters": best_hp,
                    "masked_log_loss": t_ev["masked_log_loss"],
                    "recall_at_3": t_ev["recall_at_3"],
                    "brier_score": t_ev["brier_score"],
                    "train_time_sec": f_sec,
                    "pred_latency_ms_mean": t_ev["pred_latency_ms_mean"],
                    "peak_train_memory_kib": peak_kib,
                }
            fold_summaries.append(fold_row)

    agg_methods: dict[str, Any] = {}
    mean_job_ll: dict[str, dict[str, float]] = {}
    mean_job_rec: dict[str, dict[str, float]] = {}
    for method in methods:
        mean_job_ll[method] = {jid: float(np.mean(vs)) for jid, vs in pooled_ll[method].items()}
        mean_job_rec[method] = {jid: float(np.mean(vs)) for jid, vs in pooled_rec[method].items()}
        agg_methods[method] = {
            "masked_log_loss": float(np.mean(list(mean_job_ll[method].values()))),
            "recall_at_3": float(np.mean(list(mean_job_rec[method].values()))),
            "fold_masked_log_loss_std": float(
                np.std([f["methods"][method]["masked_log_loss"] for f in fold_summaries], ddof=1)
            ),
            "fold_recall_at_3_std": float(
                np.std([f["methods"][method]["recall_at_3"] for f in fold_summaries], ddof=1)
            ),
            "mean_train_time_sec": float(np.mean(train_times[method])),
            "mean_pred_latency_ms": float(np.mean(latencies[method])),
            "mean_peak_train_memory_kib": float(np.mean(memories[method])),
            "n_unique_jobs_evaluated": len(mean_job_ll[method]),
            "n_recall_eligible_jobs": len(mean_job_rec[method]),
        }

    ll_boot = _paired_employer_bootstrap(
        mean_job_ll["point_estimate"], mean_job_ll["variational_em"], job_company, seed=seeds[0]
    )
    rec_boot = _paired_employer_bootstrap(
        mean_job_rec["point_estimate"], mean_job_rec["variational_em"], job_company, seed=seeds[0] + 1
    )

    return {
        "protocol": {
            "seeds": list(seeds),
            "n_folds": n_folds,
            "total_outer_evaluations": len(fold_summaries),
            "deduplicated_jobs": len(records),
            "employers": len(set(job_company.values())),
            "min_train_mentions": min_train_mentions,
            "mask_fraction": mask_fraction,
            "n_masks_per_job": n_masks_per_job,
            "source_sha256": source_hashes,
        },
        "summary": agg_methods,
        "variational_vs_point_estimate": {
            "masked_log_loss_vem_minus_map": ll_boot,
            "recall_at_3_vem_minus_map": rec_boot,
            "train_time_ratio_vem_over_map": float(
                agg_methods["variational_em"]["mean_train_time_sec"]
                / max(1e-9, agg_methods["point_estimate"]["mean_train_time_sec"])
            ),
            "pred_latency_ratio_vem_over_map": float(
                agg_methods["variational_em"]["mean_pred_latency_ms"]
                / max(1e-9, agg_methods["point_estimate"]["mean_pred_latency_ms"])
            ),
            "peak_memory_ratio_vem_over_map": float(
                agg_methods["variational_em"]["mean_peak_train_memory_kib"]
                / max(1e-9, agg_methods["point_estimate"]["mean_peak_train_memory_kib"])
            ),
        },
        "folds": fold_summaries,
    }
