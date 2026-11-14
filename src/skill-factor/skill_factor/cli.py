"""CLI entrypoints for preprocessing, training, evaluation, and full runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "src" / "job-pipeline") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src" / "job-pipeline"))

from careergraph_jobs.storage import ObjectStore  # noqa: E402

from .data import build_dataset, load_prepared_dataset, save_prepared_dataset  # noqa: E402
from .evaluate import (  # noqa: E402
    METHODS,
    compare_models,
    run_cross_validated_comparison,
    tune_and_fit_all,
)
from .models import SkillPredictorBundle  # noqa: E402


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _cloud_job_metadata(explicit_job_id: str = "", explicit_pipeline_id: str = "") -> dict[str, str]:
    cloud_ml_job = explicit_job_id or os.environ.get("CLOUD_ML_JOB_ID", "")
    pipeline_job = explicit_pipeline_id or os.environ.get("VERTEX_PIPELINE_JOB_ID", "")
    return {
        "cloud_ml_job_id": str(cloud_ml_job),
        "vertex_pipeline_job_id": str(pipeline_job),
        "cloud_ml_region": os.environ.get("CLOUD_ML_REGION", ""),
    }


def _load_wandb_secret(secret_resource: str) -> None:
    if not secret_resource:
        return
    from google.cloud import secretmanager

    secret = secretmanager.SecretManagerServiceClient().access_secret_version(
        request={"name": secret_resource}
    )
    os.environ["WANDB_API_KEY"] = secret.payload.data.decode("utf-8").strip()


def run_preprocess(
    store: ObjectStore,
    run_id: str,
    *,
    repo_root: Path = REPO_ROOT,
    seed: int = 7810,
    smoke: bool = False,
) -> dict[str, Any]:
    ds = build_dataset(repo_root, seed=seed, smoke=smoke)
    meta = save_prepared_dataset(store, f"runs/{run_id}/preprocessed", ds)
    meta["completed_at"] = _utc_now()
    meta["run_id"] = run_id
    store.write_json(f"runs/{run_id}/preprocessed/split_metadata.json", meta, create_only=False)
    print(
        f"[preprocess] run_id={run_id} smoke={smoke} jobs={ds.deduplicated_jobs} "
        f"vocab={len(ds.vocabulary)} train={len(ds.train_job_ids)} "
        f"val={len(ds.val_job_ids)} test={len(ds.test_job_ids)}",
        flush=True,
    )
    return meta


def run_train(
    store: ObjectStore,
    run_id: str,
    *,
    source_commit: str = "unknown",
    wandb_entity: str = "",
    wandb_project: str = "",
    wandb_secret_resource: str = "",
    wandb_mode: str = "online",
    vertex_job_id: str = "",
    pipeline_job_id: str = "",
    existing_wandb_run: Any = None,
) -> dict[str, Any]:
    ds = load_prepared_dataset(store, f"runs/{run_id}/preprocessed")
    split_meta = store.read_json(f"runs/{run_id}/preprocessed/split_metadata.json")
    cloud_meta = _cloud_job_metadata(vertex_job_id, pipeline_job_id)

    best_models, tuning_records = tune_and_fit_all(ds)

    # The method with the lower validation log loss becomes the default served method.
    primary = min(tuning_records, key=lambda m: tuning_records[m]["selected_val_masked_log_loss"])

    model_version = f"skill-factor-{run_id}"
    provenance: dict[str, Any] = {
        "run_id": run_id,
        "source_commit": source_commit,
        "trained_at": _utc_now(),
        "smoke": ds.smoke,
        "seed": ds.seed,
        "store_root": store.root,
        "prepared_dataset_sha256": split_meta["prepared_dataset_sha256"],
        "source_sha256": ds.source_sha256,
        **cloud_meta,
    }

    wb_info: dict[str, str] = {"wandb_run_id": "", "wandb_run_url": "", "wandb_project": wandb_project}
    close_wb = False
    wb_run = existing_wandb_run

    if wandb_project and wb_run is None:
        _load_wandb_secret(wandb_secret_resource)
        import wandb

        init_kwargs: dict[str, Any] = {
            "project": wandb_project,
            "name": f"{run_id}-train",
            "job_type": "smoke-train" if ds.smoke else "train",
            "mode": wandb_mode,
            "config": {
                **provenance,
                "vocabulary_size": len(ds.vocabulary),
                "train_jobs": len(ds.train_job_ids),
                "val_jobs": len(ds.val_job_ids),
                "test_jobs": len(ds.test_job_ids),
            },
        }
        if wandb_entity:
            init_kwargs["entity"] = wandb_entity
        wb_run = wandb.init(**init_kwargs)
        close_wb = True

    try:
        if wb_run is not None:
            wb_info["wandb_run_id"] = str(wb_run.id)
            wb_info["wandb_run_url"] = str(wb_run.url or "")
            provenance.update(wb_info)

            # One point per hyperparameter candidate, so the tuning is visible in W&B.
            for method, rec in tuning_records.items():
                for idx, trial in enumerate(rec["trials"]):
                    wb_run.log({"trial": idx, f"tune/{method}/val_masked_log_loss": trial["val_masked_log_loss"]})

            for method, rec in tuning_records.items():
                wb_run.summary[f"val/{method}/masked_log_loss"] = rec["selected_val_masked_log_loss"]
                wb_run.summary[f"val/{method}/recall_at_3"] = rec["selected_val_recall_at_3"]
                wb_run.summary[f"val/{method}/train_time_sec"] = rec["selected_train_time_sec"]
                wb_run.summary[f"val/{method}/peak_train_memory_kib"] = rec["selected_peak_train_memory_kib"]
                wb_run.summary[f"val/{method}/selected_hp"] = json.dumps(rec["selected_hyperparameters"])
            wb_run.summary["primary_method"] = primary
            wb_run.summary["cloud_ml_job_id"] = cloud_meta["cloud_ml_job_id"]
            wb_run.summary["vertex_pipeline_job_id"] = cloud_meta["vertex_pipeline_job_id"]

        bundle = SkillPredictorBundle(
            model_version=model_version,
            primary_method=primary,
            vocabulary=ds.vocabulary,
            models=best_models,
            provenance=provenance,
        )
        bundle_bytes = (json.dumps(bundle.to_dict(), sort_keys=True, indent=2) + "\n").encode("utf-8")
        bundle_sha256 = hashlib.sha256(bundle_bytes).hexdigest()

        store.write_bytes(f"runs/{run_id}/trained/skill_factor_bundle.json", bundle_bytes, create_only=False)
        store.write_json(f"runs/{run_id}/trained/tuning_records.json", tuning_records, create_only=False)

        train_manifest = {
            **provenance,
            "model_version": model_version,
            "primary_method": primary,
            "bundle_sha256": bundle_sha256,
            "selected_hyperparameters": {
                m: r["selected_hyperparameters"] for m, r in tuning_records.items()
            },
            "val_metrics": {
                m: {
                    "masked_log_loss": r["selected_val_masked_log_loss"],
                    "recall_at_3": r["selected_val_recall_at_3"],
                    "train_time_sec": r["selected_train_time_sec"],
                    "peak_train_memory_kib": r["selected_peak_train_memory_kib"],
                }
                for m, r in tuning_records.items()
            },
        }
        store.write_json(f"runs/{run_id}/trained/train_manifest.json", train_manifest, create_only=False)

        if wb_run is not None:
            import tempfile
            import wandb

            with tempfile.TemporaryDirectory() as tmpdir:
                bpath = Path(tmpdir) / "skill_factor_bundle.json"
                mpath = Path(tmpdir) / "train_manifest.json"
                bpath.write_bytes(bundle_bytes)
                mpath.write_text(json.dumps(train_manifest, indent=2), encoding="utf-8")
                artifact = wandb.Artifact(
                    name=f"skill-factor-{run_id}",
                    type="model",
                    metadata=train_manifest,
                )
                artifact.add_file(str(bpath))
                artifact.add_file(str(mpath))
                wb_run.log_artifact(artifact)
    finally:
        if close_wb and wb_run is not None:
            wb_run.finish()

    val_ll = ", ".join(f"{m}={r['selected_val_masked_log_loss']:.4f}" for m, r in tuning_records.items())
    print(
        f"[train] run_id={run_id} primary={primary} val_ll({val_ll}) wandb_id={wb_info['wandb_run_id']}",
        flush=True,
    )
    return train_manifest


def _difference_lines(diff: dict[str, Any]) -> list[str]:
    ll = diff["masked_log_loss_cooc_minus_freq"]
    rc = diff["recall_at_3_cooc_minus_freq"]
    return [
        "",
        "**Co-occurrence minus frequency** (paired, 95% employer-bootstrap interval):",
        "",
        f"- Masked log loss: `{ll['delta_b_minus_a']:+.4f}` (`[{ll['ci95'][0]:+.4f}, {ll['ci95'][1]:+.4f}]`)",
        f"- Recall@3: `{rc['delta_b_minus_a']:+.4f}` (`[{rc['ci95'][0]:+.4f}, {rc['ci95'][1]:+.4f}]`)",
    ]


def _render_markdown_summary(report: dict[str, Any]) -> str:
    comp = report["single_split_comparison"]
    lines = [
        f"# Skill Prediction Evaluation Report (`{report['model_version']}`)",
        "",
        f"- **Run ID:** `{report['run_id']}` (smoke={report['smoke']})",
        f"- **Default method:** `{report['primary_method']}`",
        f"- **Source commit:** `{report['source_commit']}`",
        f"- **Vertex CustomJob ID:** `{report.get('cloud_ml_job_id') or 'n/a'}`",
        f"- **Vertex Pipeline ID:** `{report.get('vertex_pipeline_job_id') or 'n/a'}`",
        f"- **W&B Run URL:** {report.get('wandb_run_url') or 'n/a'}",
        "",
        "## Held-Out Test Set",
        "",
        "| Method | Selected Hyperparameters | Masked Log Loss | Recall@3 | Fit Time (s) | Pred Latency (ms/job) | Model Size (KiB) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name in METHODS:
        m = comp["methods"][name]
        hp_str = ", ".join(f"{k}={v}" for k, v in m["selected_hyperparameters"].items())
        lines.append(
            f"| `{name}` | `{hp_str}` | {m['masked_log_loss']:.4f} | {m['recall_at_3']:.4f} | "
            f"{m['train_time_sec']:.4f} | {m['pred_latency_ms_mean']:.3f} | {m['checkpoint_kib']:.1f} |"
        )
    lines.extend(_difference_lines(comp["cooccurrence_vs_frequency"]))

    if "cross_validation" in report:
        cv = report["cross_validation"]
        lines.extend([
            "",
            f"## Employer-Grouped {cv['protocol']['n_folds']}-Fold Cross-Validation "
            f"(Seeds {cv['protocol']['seeds']}, {cv['protocol']['deduplicated_jobs']} Postings)",
            "",
            "| Method | Mean Masked Log Loss (±Fold SD) | Mean Recall@3 (±Fold SD) |",
            "|---|---:|---:|",
        ])
        for name in METHODS:
            cm = cv["summary"][name]
            lines.append(
                f"| `{name}` | {cm['masked_log_loss']:.4f} (±{cm['fold_masked_log_loss_std']:.4f}) | "
                f"{cm['recall_at_3']:.4f} (±{cm['fold_recall_at_3_std']:.4f}) |"
            )
        lines.extend(_difference_lines(cv["cooccurrence_vs_frequency"]))

    return "\n".join(lines) + "\n"


def run_evaluate(
    store: ObjectStore,
    run_id: str,
    *,
    repo_root: Path = REPO_ROOT,
    with_cv: bool = False,
    wandb_entity: str = "",
    wandb_project: str = "",
    wandb_secret_resource: str = "",
    wandb_mode: str = "online",
    vertex_job_id: str = "",
    pipeline_job_id: str = "",
    existing_wandb_run: Any = None,
) -> dict[str, Any]:
    ds = load_prepared_dataset(store, f"runs/{run_id}/preprocessed")
    bundle = SkillPredictorBundle.from_dict(store.read_json(f"runs/{run_id}/trained/skill_factor_bundle.json"))
    tuning_records = store.read_json(f"runs/{run_id}/trained/tuning_records.json")
    train_manifest = store.read_json(f"runs/{run_id}/trained/train_manifest.json")
    cloud_meta = _cloud_job_metadata(vertex_job_id, pipeline_job_id)

    single_comp = compare_models(bundle.models, tuning_records, ds.test_instances, seed=ds.seed)

    report: dict[str, Any] = {
        "run_id": run_id,
        "evaluated_at": _utc_now(),
        "model_version": bundle.model_version,
        "primary_method": bundle.primary_method,
        "smoke": ds.smoke,
        "source_commit": train_manifest.get("source_commit", "unknown"),
        "bundle_sha256": train_manifest.get("bundle_sha256", ""),
        "prepared_dataset_sha256": train_manifest.get("prepared_dataset_sha256", ""),
        "wandb_run_id": train_manifest.get("wandb_run_id", ""),
        "wandb_run_url": train_manifest.get("wandb_run_url", ""),
        "cloud_ml_job_id": cloud_meta["cloud_ml_job_id"] or train_manifest.get("cloud_ml_job_id", ""),
        "vertex_pipeline_job_id": (
            cloud_meta["vertex_pipeline_job_id"] or train_manifest.get("vertex_pipeline_job_id", "")
        ),
        "single_split_comparison": single_comp,
    }

    if with_cv and not ds.smoke:
        report["cross_validation"] = run_cross_validated_comparison(repo_root)

    close_wb = False
    wb_run = existing_wandb_run
    if wandb_project and wb_run is None:
        _load_wandb_secret(wandb_secret_resource)
        import wandb

        init_kwargs: dict[str, Any] = {
            "project": wandb_project,
            "name": f"{run_id}-eval",
            "job_type": "smoke-eval" if ds.smoke else "evaluate",
            "mode": wandb_mode,
            "config": {
                "run_id": run_id,
                "train_wandb_run_id": train_manifest.get("wandb_run_id", ""),
                "bundle_sha256": train_manifest.get("bundle_sha256", ""),
                **cloud_meta,
            },
        }
        if wandb_entity:
            init_kwargs["entity"] = wandb_entity
        wb_run = wandb.init(**init_kwargs)
        close_wb = True

    try:
        if wb_run is not None:
            if not report["wandb_run_url"]:
                report["wandb_run_id"] = str(wb_run.id)
                report["wandb_run_url"] = str(wb_run.url or "")
            else:
                report["eval_wandb_run_id"] = str(wb_run.id)
                report["eval_wandb_run_url"] = str(wb_run.url or "")

            for method, m in single_comp["methods"].items():
                wb_run.summary[f"test/{method}/masked_log_loss"] = m["masked_log_loss"]
                wb_run.summary[f"test/{method}/recall_at_3"] = m["recall_at_3"]
                wb_run.summary[f"test/{method}/brier_score"] = m["brier_score"]
                wb_run.summary[f"test/{method}/pred_latency_ms_mean"] = m["pred_latency_ms_mean"]
                wb_run.summary[f"test/{method}/checkpoint_kib"] = m["checkpoint_kib"]
            if "cross_validation" in report:
                for method, cm in report["cross_validation"]["summary"].items():
                    wb_run.summary[f"cv/{method}/masked_log_loss"] = cm["masked_log_loss"]
                    wb_run.summary[f"cv/{method}/recall_at_3"] = cm["recall_at_3"]
    finally:
        if close_wb and wb_run is not None:
            wb_run.finish()

    md_summary = _render_markdown_summary(report)
    store.write_json(f"runs/{run_id}/evaluated/evaluation_report.json", report, create_only=False)
    store.write_bytes(
        f"runs/{run_id}/evaluated/comparison_summary.md",
        md_summary.encode("utf-8"),
        create_only=False,
    )

    test_ll = ", ".join(f"{m}={v['masked_log_loss']:.4f}" for m, v in single_comp["methods"].items())
    test_rec = ", ".join(f"{m}={v['recall_at_3']:.4f}" for m, v in single_comp["methods"].items())
    print(f"[evaluate] run_id={run_id} test_ll({test_ll}) test_rec3({test_rec})", flush=True)
    return report


def run_all(
    store: ObjectStore,
    run_id: str,
    *,
    repo_root: Path = REPO_ROOT,
    seed: int = 7810,
    smoke: bool = False,
    with_cv: bool = False,
    source_commit: str = "unknown",
    wandb_entity: str = "",
    wandb_project: str = "",
    wandb_secret_resource: str = "",
    wandb_mode: str = "online",
    vertex_job_id: str = "",
    pipeline_job_id: str = "",
    export_bundle_path: Path | None = None,
) -> dict[str, Any]:
    run_preprocess(store, run_id, repo_root=repo_root, seed=seed, smoke=smoke)

    wb_run = None
    if wandb_project:
        _load_wandb_secret(wandb_secret_resource)
        import wandb

        cloud_meta = _cloud_job_metadata(vertex_job_id, pipeline_job_id)
        init_kwargs: dict[str, Any] = {
            "project": wandb_project,
            "name": run_id,
            "job_type": "smoke" if smoke else "train-eval",
            "mode": wandb_mode,
            "config": {
                "run_id": run_id,
                "seed": seed,
                "smoke": smoke,
                "with_cv": with_cv,
                "source_commit": source_commit,
                "store_root": store.root,
                **cloud_meta,
            },
        }
        if wandb_entity:
            init_kwargs["entity"] = wandb_entity
        wb_run = wandb.init(**init_kwargs)

    try:
        run_train(
            store,
            run_id,
            source_commit=source_commit,
            wandb_entity=wandb_entity,
            wandb_project=wandb_project,
            wandb_secret_resource=wandb_secret_resource,
            wandb_mode=wandb_mode,
            vertex_job_id=vertex_job_id,
            pipeline_job_id=pipeline_job_id,
            existing_wandb_run=wb_run,
        )
        report = run_evaluate(
            store,
            run_id,
            repo_root=repo_root,
            with_cv=with_cv,
            wandb_entity=wandb_entity,
            wandb_project=wandb_project,
            wandb_secret_resource=wandb_secret_resource,
            wandb_mode=wandb_mode,
            vertex_job_id=vertex_job_id,
            pipeline_job_id=pipeline_job_id,
            existing_wandb_run=wb_run,
        )
    finally:
        if wb_run is not None:
            wb_run.finish()

    if export_bundle_path is not None:
        export_bundle_path.parent.mkdir(parents=True, exist_ok=True)
        export_bundle_path.write_bytes(store.read_bytes(f"runs/{run_id}/trained/skill_factor_bundle.json"))

    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CareerGraph skill prediction CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--store", required=True, help="Local directory or gs://bucket/prefix")
        p.add_argument("--run-id", required=True, help="Unique run identifier")

    def add_wandb(p: argparse.ArgumentParser) -> None:
        p.add_argument("--wandb-entity", default="")
        p.add_argument("--wandb-project", default="")
        p.add_argument("--wandb-secret-resource", default="")
        p.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
        p.add_argument("--vertex-job-id", default="")
        p.add_argument("--pipeline-job-id", default="")

    p_pre = sub.add_parser("preprocess")
    add_common(p_pre)
    p_pre.add_argument("--seed", type=int, default=7810)
    p_pre.add_argument("--smoke", action="store_true")
    p_pre.add_argument("--smoke-mode", choices=("true", "false"), default=None)

    p_trn = sub.add_parser("train")
    add_common(p_trn)
    add_wandb(p_trn)
    p_trn.add_argument("--source-commit", default="unknown")

    p_evl = sub.add_parser("evaluate")
    add_common(p_evl)
    add_wandb(p_evl)
    p_evl.add_argument("--cv", action="store_true")
    p_evl.add_argument("--cv-mode", choices=("true", "false"), default=None)

    p_all = sub.add_parser("run-all")
    add_common(p_all)
    add_wandb(p_all)
    p_all.add_argument("--seed", type=int, default=7810)
    p_all.add_argument("--smoke", action="store_true")
    p_all.add_argument("--smoke-mode", choices=("true", "false"), default=None)
    p_all.add_argument("--cv", action="store_true")
    p_all.add_argument("--cv-mode", choices=("true", "false"), default=None)
    p_all.add_argument("--source-commit", default="unknown")
    p_all.add_argument("--export-bundle", default="", help="Optional local path to export bundle JSON")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    store = ObjectStore(args.store)

    if args.command == "preprocess":
        is_smoke = (args.smoke_mode == "true") if args.smoke_mode is not None else bool(args.smoke)
        run_preprocess(store, args.run_id, seed=args.seed, smoke=is_smoke)
        return 0
    if args.command == "train":
        run_train(
            store,
            args.run_id,
            source_commit=args.source_commit,
            wandb_entity=args.wandb_entity,
            wandb_project=args.wandb_project,
            wandb_secret_resource=args.wandb_secret_resource,
            wandb_mode=args.wandb_mode,
            vertex_job_id=args.vertex_job_id,
            pipeline_job_id=args.pipeline_job_id,
        )
        return 0
    if args.command == "evaluate":
        is_cv = (args.cv_mode == "true") if args.cv_mode is not None else bool(args.cv)
        run_evaluate(
            store,
            args.run_id,
            with_cv=is_cv,
            wandb_entity=args.wandb_entity,
            wandb_project=args.wandb_project,
            wandb_secret_resource=args.wandb_secret_resource,
            wandb_mode=args.wandb_mode,
            vertex_job_id=args.vertex_job_id,
            pipeline_job_id=args.pipeline_job_id,
        )
        return 0
    if args.command == "run-all":
        is_smoke = (args.smoke_mode == "true") if args.smoke_mode is not None else bool(args.smoke)
        is_cv = (args.cv_mode == "true") if args.cv_mode is not None else bool(args.cv)
        export_path = Path(args.export_bundle) if args.export_bundle else None
        run_all(
            store,
            args.run_id,
            seed=args.seed,
            smoke=is_smoke,
            with_cv=is_cv,
            source_commit=args.source_commit,
            wandb_entity=args.wandb_entity,
            wandb_project=args.wandb_project,
            wandb_secret_resource=args.wandb_secret_resource,
            wandb_mode=args.wandb_mode,
            vertex_job_id=args.vertex_job_id,
            pipeline_job_id=args.pipeline_job_id,
            export_bundle_path=export_path,
        )
        return 0
    raise ValueError(f"Unexpected command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
