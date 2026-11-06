"""Compile separate preprocessing and full JD/index Vertex Pipeline specs."""

import argparse
import os

from kfp import compiler, dsl


IMAGE = os.environ.get("JOB_PIPELINE_IMAGE", "")


@dsl.container_component
def validate_export_component(store: str, tracker_run_id: str, run_id: str):
    return dsl.ContainerSpec(
        image=IMAGE, command=["python", "-m", "careergraph_jobs"],
        args=["--store", store, "validate-export", "--tracker-run", tracker_run_id,
              "--run-id", run_id],
    )


@dsl.container_component
def ingest_diff_component(store: str, tracker_run_id: str, run_id: str):
    return dsl.ContainerSpec(
        image=IMAGE, command=["python", "-m", "careergraph_jobs"],
        args=["--store", store, "ingest", "--tracker-run", tracker_run_id,
              "--run-id", run_id],
    )


@dsl.container_component
def screen_titles_component(store: str, run_id: str):
    return dsl.ContainerSpec(
        image=IMAGE, command=["python", "-m", "careergraph_jobs"],
        args=["--store", store, "screen-titles", "--run-id", run_id],
    )


@dsl.container_component
def refresh_source_jds_component(store: str, run_id: str):
    return dsl.ContainerSpec(
        image=IMAGE, command=["python", "-m", "careergraph_jobs"],
        args=["--store", store, "refresh-source-jds", "--run-id", run_id],
    )


@dsl.container_component
def check_jds_component(store: str, run_id: str):
    return dsl.ContainerSpec(
        image=IMAGE, command=["python", "-m", "careergraph_jobs"],
        args=["--store", store, "check-jds", "--run-id", run_id],
    )


@dsl.container_component
def finalize_preprocessing_component(store: str, run_id: str):
    return dsl.ContainerSpec(
        image=IMAGE, command=["python", "-m", "careergraph_jobs"],
        args=["--store", store, "preprocess-finalize", "--run-id", run_id],
    )


@dsl.pipeline(name="careergraph-preprocess", description="Validate, diff and screen a Tracker export without parsing")
def preprocess_pipeline(store: str, tracker_run_id: str, run_id: str):
    validated = validate_export_component(store=store, tracker_run_id=tracker_run_id, run_id=run_id)
    validated.set_memory_limit("2Gi")
    ingested = ingest_diff_component(store=store, tracker_run_id=tracker_run_id,
                                     run_id=run_id).after(validated)
    ingested.set_memory_limit("2Gi")
    screened = screen_titles_component(store=store, run_id=run_id).after(ingested)
    screened.set_memory_limit("2Gi")
    refreshed = refresh_source_jds_component(store=store, run_id=run_id).after(screened)
    refreshed.set_memory_limit("2Gi")
    checked = check_jds_component(store=store, run_id=run_id).after(refreshed)
    checked.set_memory_limit("2Gi")
    finalized = finalize_preprocessing_component(store=store, run_id=run_id).after(checked)
    finalized.set_memory_limit("2Gi")


@dsl.container_component
def parse_component(store: str, run_id: str, model: str):
    return dsl.ContainerSpec(
        image=IMAGE,
        command=["python", "-m", "careergraph_jobs"],
        args=["--store", store, "parse", "--run-id", run_id, "--model", model],
    )


@dsl.container_component
def audit_component(store: str, run_id: str, model: str):
    return dsl.ContainerSpec(
        image=IMAGE,
        command=["python", "-m", "careergraph_jobs"],
        args=["--store", store, "audit", "--run-id", run_id, "--model", model],
    )


@dsl.container_component
def index_component(store: str, run_id: str, project: str):
    return dsl.ContainerSpec(
        image=IMAGE,
        command=["python", "-m", "careergraph_jobs"],
        args=["--store", store, "index", "--run-id", run_id, "--project", project],
    )


@dsl.container_component
def publish_component(store: str, run_id: str):
    return dsl.ContainerSpec(
        image=IMAGE,
        command=["python", "-m", "careergraph_jobs"],
        args=["--store", store, "publish", "--run-id", run_id],
    )


@dsl.pipeline(name="careergraph-jobs-full", description="Parse, audit and index a previously ingested export")
def full_pipeline(store: str, run_id: str, model: str, project: str):
    # Parser and audit use the existing OpenAI-compatible Vertex MaaS client.
    # KFP container tasks do not inherit Cloud Run Job environment variables.
    vertex_openai_url = (
        f"https://aiplatform.googleapis.com/v1/projects/{project}/"
        "locations/global/endpoints/openapi"
    )
    parsed = parse_component(store=store, run_id=run_id, model=model)
    parsed.set_env_variable("OPENAI_BASE_URL", vertex_openai_url)
    audited = audit_component(store=store, run_id=run_id, model=model).after(parsed)
    audited.set_env_variable("OPENAI_BASE_URL", vertex_openai_url)
    indexed = index_component(store=store, run_id=run_id, project=project).after(audited)
    publish_component(store=store, run_id=run_id).after(indexed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--output", required=True)
    cli.add_argument("--mode", choices=("preprocess", "full"), default="preprocess")
    args = cli.parse_args()
    if not IMAGE:
        cli.error("Set JOB_PIPELINE_IMAGE to the Artifact Registry image URI")
    compiler.Compiler().compile(preprocess_pipeline if args.mode == "preprocess" else full_pipeline,
                                package_path=args.output)
