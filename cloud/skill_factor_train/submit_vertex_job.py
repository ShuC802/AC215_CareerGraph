"""Submit a reproducible Vertex AI CustomJob for skill-factor modeling."""

from __future__ import annotations

import argparse
from google.cloud import aiplatform


def build_worker_pool_specs(
    *,
    image_uri: str,
    store: str,
    run_id: str,
    source_commit: str,
    seed: int,
    wandb_entity: str,
    wandb_project: str,
    wandb_secret_resource: str,
    smoke: bool,
    with_cv: bool,
    machine_type: str,
) -> list[dict]:
    args = [
        "run-all",
        "--store",
        store,
        "--run-id",
        run_id,
        "--seed",
        str(seed),
        "--source-commit",
        source_commit,
        "--wandb-entity",
        wandb_entity,
        "--wandb-project",
        wandb_project,
        "--wandb-secret-resource",
        wandb_secret_resource,
        "--smoke-mode",
        "true" if smoke else "false",
        "--cv-mode",
        "true" if with_cv else "false",
    ]
    return [
        {
            "machine_spec": {"machine_type": machine_type},
            "replica_count": 1,
            "container_spec": {
                "image_uri": image_uri,
                "args": args,
            },
        }
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--region", default="us-central1")
    parser.add_argument("--staging-bucket", required=True, help="gs://bucket[/prefix] for Vertex staging")
    parser.add_argument("--image-uri", required=True, help="Immutable Artifact Registry image URI")
    parser.add_argument("--store", required=True, help="gs://bucket/prefix for dataset/checkpoint/eval artifacts")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--source-commit", default="unknown")
    parser.add_argument("--seed", type=int, default=7810)
    parser.add_argument("--wandb-entity", default="kangpingliu-harvard-university")
    parser.add_argument("--wandb-project", default="careergraph-ms3")
    parser.add_argument("--wandb-secret-resource", required=True)
    parser.add_argument("--machine-type", default="n1-standard-4")
    parser.add_argument("--service-account", default="")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cv", action="store_true")
    parser.add_argument("--sync", action="store_true", help="Wait for CustomJob completion")
    args = parser.parse_args()

    aiplatform.init(
        project=args.project,
        location=args.region,
        staging_bucket=args.staging_bucket,
    )
    specs = build_worker_pool_specs(
        image_uri=args.image_uri,
        store=args.store,
        run_id=args.run_id,
        source_commit=args.source_commit,
        seed=args.seed,
        wandb_entity=args.wandb_entity,
        wandb_project=args.wandb_project,
        wandb_secret_resource=args.wandb_secret_resource,
        smoke=args.smoke,
        with_cv=args.cv,
        machine_type=args.machine_type,
    )
    job = aiplatform.CustomJob(
        display_name=f"skill-factor-{args.run_id}".lower().replace("_", "-"),
        worker_pool_specs=specs,
    )
    run_kwargs: dict[str, object] = {"sync": args.sync}
    if args.service_account:
        run_kwargs["service_account"] = args.service_account
    job.run(**run_kwargs)
    print(f"CustomJob resource_name={job.resource_name} state={job.state}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
