"""Compile the four offline JD/index stages into a Vertex AI Pipeline spec."""

import argparse
import os

from kfp import compiler, dsl


IMAGE = os.environ.get("JOB_PIPELINE_IMAGE", "")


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


@dsl.pipeline(name="careergraph-jobs", description="Parse, audit and index one immutable Tracker export")
def job_pipeline(store: str, run_id: str, model: str, project: str):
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
    args = cli.parse_args()
    if not IMAGE:
        cli.error("Set JOB_PIPELINE_IMAGE to the Artifact Registry image URI")
    compiler.Compiler().compile(job_pipeline, package_path=args.output)
