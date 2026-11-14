"""Compile and optionally submit the 3-step Vertex AI Pipeline for skill-factor modeling."""

import argparse
import os
from pathlib import Path
from urllib.parse import urlparse

from kfp import compiler, dsl

DEFAULT_IMAGE = os.environ.get(
    "SKILL_FACTOR_IMAGE",
    "us-central1-docker.pkg.dev/ap-215/ms3/skill-factor-train:latest",
)


def make_skill_factor_pipeline(image_uri: str):
    @dsl.container_component
    def preprocess_skill_matrix_component(
        store: str,
        run_id: str,
        seed: str,
        smoke_mode: str,
    ):
        return dsl.ContainerSpec(
            image=image_uri,
            command=["python", "-m", "skill_factor"],
            args=[
                "preprocess",
                "--store",
                store,
                "--run-id",
                run_id,
                "--seed",
                seed,
                "--smoke-mode",
                smoke_mode,
            ],
        )

    @dsl.container_component
    def train_skill_factor_component(
        store: str,
        run_id: str,
        source_commit: str,
        wandb_entity: str,
        wandb_project: str,
        wandb_secret_resource: str,
        pipeline_job_id: str,
    ):
        return dsl.ContainerSpec(
            image=image_uri,
            command=["python", "-m", "skill_factor"],
            args=[
                "train",
                "--store",
                store,
                "--run-id",
                run_id,
                "--source-commit",
                source_commit,
                "--wandb-entity",
                wandb_entity,
                "--wandb-project",
                wandb_project,
                "--wandb-secret-resource",
                wandb_secret_resource,
                "--pipeline-job-id",
                pipeline_job_id,
            ],
        )

    @dsl.container_component
    def evaluate_skill_factor_component(
        store: str,
        run_id: str,
        wandb_entity: str,
        wandb_project: str,
        wandb_secret_resource: str,
        pipeline_job_id: str,
        cv_mode: str,
    ):
        return dsl.ContainerSpec(
            image=image_uri,
            command=["python", "-m", "skill_factor"],
            args=[
                "evaluate",
                "--store",
                store,
                "--run-id",
                run_id,
                "--wandb-entity",
                wandb_entity,
                "--wandb-project",
                wandb_project,
                "--wandb-secret-resource",
                wandb_secret_resource,
                "--pipeline-job-id",
                pipeline_job_id,
                "--cv-mode",
                cv_mode,
            ],
        )

    @dsl.pipeline(
        name="careergraph-skill-factor-pipeline",
        description="Automated preprocessing, MAP vs Variational EM training, and held-out evaluation.",
    )
    def _pipeline(
        store: str,
        run_id: str,
        source_commit: str = "unknown",
        seed: str = "7810",
        wandb_entity: str = "",
        wandb_project: str = "careergraph-ms3",
        wandb_secret_resource: str = "",
        smoke_mode: str = "false",
        cv_mode: str = "false",
    ):
        preprocessed = preprocess_skill_matrix_component(
            store=store,
            run_id=run_id,
            seed=seed,
            smoke_mode=smoke_mode,
        )
        preprocessed.set_cpu_limit("2")
        preprocessed.set_memory_limit("4Gi")
        preprocessed.set_caching_options(False)

        trained = train_skill_factor_component(
            store=store,
            run_id=run_id,
            source_commit=source_commit,
            wandb_entity=wandb_entity,
            wandb_project=wandb_project,
            wandb_secret_resource=wandb_secret_resource,
            pipeline_job_id=dsl.PIPELINE_JOB_ID_PLACEHOLDER,
        ).after(preprocessed)
        trained.set_cpu_limit("2")
        trained.set_memory_limit("4Gi")
        trained.set_caching_options(False)

        evaluated = evaluate_skill_factor_component(
            store=store,
            run_id=run_id,
            wandb_entity=wandb_entity,
            wandb_project=wandb_project,
            wandb_secret_resource=wandb_secret_resource,
            pipeline_job_id=dsl.PIPELINE_JOB_ID_PLACEHOLDER,
            cv_mode=cv_mode,
        ).after(trained)
        evaluated.set_cpu_limit("2")
        evaluated.set_memory_limit("4Gi")
        evaluated.set_caching_options(False)

    return _pipeline


skill_factor_pipeline = make_skill_factor_pipeline(DEFAULT_IMAGE)


def _upload_gcs_uri(local_path: Path, gcs_uri: str, project: str) -> None:
    from google.cloud import storage

    parsed = urlparse(gcs_uri)
    if parsed.scheme != "gs" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError(f"Invalid GCS URI: {gcs_uri}")
    client = storage.Client(project=project or None)
    blob = client.bucket(parsed.netloc).blob(parsed.path.strip("/"))
    blob.upload_from_filename(str(local_path))
    print(f"Uploaded compiled pipeline spec to {gcs_uri}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-uri", default=os.environ.get("SKILL_FACTOR_IMAGE", ""))
    parser.add_argument("--output", required=True, help="Output compiled pipeline YAML/JSON path")
    parser.add_argument("--gcs-spec-uri", default="", help="Optional gs:// URI to archive compiled spec")
    parser.add_argument("--submit", action="store_true", help="Submit PipelineJob to Vertex AI")
    parser.add_argument("--project", default="")
    parser.add_argument("--region", default="us-central1")
    parser.add_argument("--pipeline-root", default="")
    parser.add_argument("--service-account", default="")
    parser.add_argument("--store", default="")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--source-commit", default="unknown")
    parser.add_argument("--seed", type=int, default=7810)
    parser.add_argument("--wandb-entity", default="")
    parser.add_argument("--wandb-project", default="careergraph-ms3")
    parser.add_argument("--wandb-secret-resource", default="")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cv", action="store_true")
    parser.add_argument("--sync", action="store_true", help="Wait for pipeline completion")
    args = parser.parse_args()

    if not args.image_uri:
        parser.error("Provide --image-uri or set SKILL_FACTOR_IMAGE")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pipeline_fn = make_skill_factor_pipeline(args.image_uri)
    compiler.Compiler().compile(pipeline_func=pipeline_fn, package_path=str(out_path))
    print(f"Compiled pipeline spec to {out_path}", flush=True)

    if args.gcs_spec_uri:
        _upload_gcs_uri(out_path, args.gcs_spec_uri, args.project)

    if args.submit:
        if not (args.project and args.pipeline_root and args.store and args.run_id):
            parser.error("--submit requires --project, --pipeline-root, --store, and --run-id")
        from google.cloud import aiplatform

        aiplatform.init(project=args.project, location=args.region)
        params = {
            "store": args.store,
            "run_id": args.run_id,
            "source_commit": args.source_commit,
            "seed": str(args.seed),
            "wandb_entity": args.wandb_entity,
            "wandb_project": args.wandb_project,
            "wandb_secret_resource": args.wandb_secret_resource,
            "smoke_mode": "true" if args.smoke else "false",
            "cv_mode": "true" if args.cv else "false",
        }

        template_ref = args.gcs_spec_uri or str(out_path)
        job = aiplatform.PipelineJob(
            display_name=f"skill-factor-{args.run_id}".lower().replace("_", "-"),
            template_path=template_ref,
            pipeline_root=args.pipeline_root,
            parameter_values=params,
            enable_caching=False,
        )
        submit_kwargs = {"service_account": args.service_account} if args.service_account else {}
        job.submit(**submit_kwargs)
        print(f"Submitted PipelineJob resource_name={job.resource_name}", flush=True)
        if args.sync:
            job.wait()
            print(f"PipelineJob finished state={job.state}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
