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
from .models import AnySkillModel, CooccurrenceModel, FrequencyBaseline, PROB_EPS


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


METHODS = ("frequency", "cooccurrence")


def candidate_grids(smoke: bool = False, absent_known: bool = True) -> dict[str, list[dict[str, Any]]]:
    """absent_known=False is the case the app serves: no skill is ever given as absent, so neg_weight
    has no effect and is not searched; pos_weight is searched instead."""
    if smoke:
        taus = [5.0, 10.0]
        neg_w = [0.0, 0.25]
        alphas = [0.5, 1.0]
    else:
        taus = [2.0, 5.0, 10.0, 20.0]
        neg_w = [0.0, 0.25, 0.5, 1.0]
        alphas = [0.25, 0.5, 1.0, 2.0]

    if not absent_known:
        return {
            "frequency": [{"alpha": a} for a in alphas],
            "cooccurrence": [{"tau": t, "neg_weight": 0.0, "alpha": 1.0, "pos_weight": pw}
                             for t in taus for pw in ([0.5, 1.0] if smoke else [0.25, 0.5, 0.75, 1.0])],
        }
    return {
        "frequency": [{"alpha": a} for a in alphas],
        "cooccurrence": [{"tau": t, "neg_weight": nw, "alpha": 1.0} for t in taus for nw in neg_w],
    }


def _build_model(method: str, hp: dict[str, Any]) -> AnySkillModel:
    if method == "frequency":
        return FrequencyBaseline(alpha=float(hp["alpha"]))
    if method == "cooccurrence":
        return CooccurrenceModel(
            tau=float(hp["tau"]),
            neg_weight=float(hp["neg_weight"]),
            alpha=float(hp.get("alpha", 1.0)),
            pos_weight=float(hp.get("pos_weight", 1.0)),
        )
    raise ValueError(f"Unknown method: {method}")


def tune_and_fit_all(
    ds: PreparedDataset,
) -> tuple[dict[str, AnySkillModel], dict[str, Any]]:
    """Tune both methods on ds.val_instances, with models fitted on ds.train_matrix."""
    grids = candidate_grids(smoke=ds.smoke, absent_known=ds.absent_known)

    best_models: dict[str, AnySkillModel] = {}
    tuning_records: dict[str, Any] = {}

    for method in METHODS:
        trials: list[dict[str, Any]] = []
        best_val_ll = float("inf")
        best_model: AnySkillModel | None = None
        best_trial: dict[str, Any] | None = None
        total_tune_sec = 0.0

        for hp in grids[method]:
            model, fit_sec, peak_kib = measure_fit(
                lambda m=method, h=hp: _build_model(m, h).fit(ds.train_matrix)
            )
            total_tune_sec += fit_sec
            val_metrics = evaluate_model(model, ds.val_instances, measure_single_latency=False)
            trial_summary = {
                "hyperparameters": dict(hp),
                "val_masked_log_loss": val_metrics["masked_log_loss"],
                "val_recall_at_3": val_metrics["recall_at_3"],
                "val_brier_score": val_metrics["brier_score"],
                "train_time_sec": fit_sec,
                "peak_train_memory_kib": peak_kib,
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
    """Evaluate the fitted models on held-out test instances and compare them pairwise."""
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

    freq_job = raw_evals["frequency"]["_per_job"]
    cooc_job = raw_evals["cooccurrence"]["_per_job"]
    return {
        "methods": summary_by_method,
        "cooccurrence_vs_frequency": {
            "masked_log_loss_cooc_minus_freq": _paired_employer_bootstrap(
                freq_job["masked_log_loss"], cooc_job["masked_log_loss"], freq_job["company"], seed=seed
            ),
            "recall_at_3_cooc_minus_freq": _paired_employer_bootstrap(
                freq_job["recall_at_3"], cooc_job["recall_at_3"], freq_job["company"], seed=seed + 1
            ),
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
    jobs_path=None,
    jds_path=None,
    absent_known: bool = True,
) -> dict[str, Any]:
    """Multi-seed employer-grouped 5-fold cross-validation across all unique postings.
    jobs_path and jds_path default to the repository baseline; a job release passes its own files.
    absent_known=False scores the case the app serves (see make_masked_instances)."""
    records, patterns, source_hashes = load_deduplicated_records(repo_root, smoke=False, seed=seeds[0],
                                                                 jobs_path=jobs_path, jds_path=jds_path)
    candidate_skills = sorted(patterns.keys())
    grids = candidate_grids(smoke=False, absent_known=absent_known)

    fold_summaries: list[dict[str, Any]] = []
    pooled_ll: dict[str, dict[str, list[float]]] = {m: defaultdict(list) for m in METHODS}
    pooled_rec: dict[str, dict[str, list[float]]] = {m: defaultdict(list) for m in METHODS}
    job_company = {r["job_id"]: r["company"] for r in records}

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
                absent_known=absent_known,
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
                absent_known=absent_known,
            )

            fold_row: dict[str, Any] = {"seed": seed, "fold": fold_idx, "vocab_size": len(vocab), "methods": {}}
            for method in METHODS:
                best_hp = None
                best_vll = float("inf")
                for hp in grids[method]:
                    cand = _build_model(method, hp).fit(in_train_mat)
                    v_ev = evaluate_model(cand, in_val_inst, measure_single_latency=False)
                    if v_ev["masked_log_loss"] < best_vll:
                        best_vll = v_ev["masked_log_loss"]
                        best_hp = dict(hp)
                assert best_hp is not None
                # Refit the selected hyperparameters on the full dev fold, then score the outer test fold once
                fitted = _build_model(method, best_hp).fit(dev_mat)
                t_ev = evaluate_model(fitted, test_inst, measure_single_latency=False)

                for jid, val in t_ev["_per_job"]["masked_log_loss"].items():
                    pooled_ll[method][jid].append(val)
                for jid, val in t_ev["_per_job"]["recall_at_3"].items():
                    pooled_rec[method][jid].append(val)

                fold_row["methods"][method] = {
                    "selected_hyperparameters": best_hp,
                    "masked_log_loss": t_ev["masked_log_loss"],
                    "recall_at_3": t_ev["recall_at_3"],
                    "brier_score": t_ev["brier_score"],
                }
            fold_summaries.append(fold_row)

    agg_methods: dict[str, Any] = {}
    mean_job_ll: dict[str, dict[str, float]] = {}
    mean_job_rec: dict[str, dict[str, float]] = {}
    for method in METHODS:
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
            "n_unique_jobs_evaluated": len(mean_job_ll[method]),
            "n_recall_eligible_jobs": len(mean_job_rec[method]),
        }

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
        "cooccurrence_vs_frequency": {
            "masked_log_loss_cooc_minus_freq": _paired_employer_bootstrap(
                mean_job_ll["frequency"], mean_job_ll["cooccurrence"], job_company, seed=seeds[0]
            ),
            "recall_at_3_cooc_minus_freq": _paired_employer_bootstrap(
                mean_job_rec["frequency"], mean_job_rec["cooccurrence"], job_company, seed=seeds[0] + 1
            ),
        },
        "folds": fold_summaries,
    }
