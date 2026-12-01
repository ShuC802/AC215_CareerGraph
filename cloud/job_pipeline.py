"""Compile separate preprocessing and full JD/index Vertex Pipeline specs."""

import argparse
import os

from kfp import compiler, dsl


IMAGE = os.environ.get("JOB_PIPELINE_IMAGE", "")
# The Vertex LLM endpoint must be a literal in the compiled spec. A pipeline
# parameter inside an f-string passed to set_env_variable is NOT resolved at
# runtime: the container received "{{channel:task=;name=project;...}}" as the
# project and every LLM call failed with 403 (run pool_20261128_v3).
LLM_PROJECT = os.environ.get("CAREERGRAPH_LLM_PROJECT", "")


def vertex_openai_url() -> str:
    if not LLM_PROJECT:
        raise SystemExit("Set CAREERGRAPH_LLM_PROJECT to the GCP project that serves the Vertex LLM")
    return f"https://aiplatform.googleapis.com/v1/projects/{LLM_PROJECT}/locations/global/endpoints/openapi"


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


def preprocessing_tasks(store, tracker_run_id, run_id):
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
    return finalized


@dsl.pipeline(name="careergraph-preprocess", description="Validate, diff and screen a Tracker export without parsing")
def preprocess_pipeline(store: str, tracker_run_id: str, run_id: str):
    preprocessing_tasks(store, tracker_run_id, run_id)


@dsl.container_component
def parse_component(store: str, run_id: str, model: str):
    return dsl.ContainerSpec(
        image=IMAGE,
        command=["python", "-m", "careergraph_jobs"],
        args=["--store", store, "legacy-parse", "--run-id", run_id, "--model", model],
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
    parsed = parse_component(store=store, run_id=run_id, model=model)
    parsed.set_env_variable("OPENAI_BASE_URL", vertex_openai_url())
    audited = audit_component(store=store, run_id=run_id, model=model).after(parsed)
    audited.set_env_variable("OPENAI_BASE_URL", vertex_openai_url())
    indexed = index_component(store=store, run_id=run_id, project=project).after(audited)
    publish_component(store=store, run_id=run_id).after(indexed)


@dsl.container_component
def parse_prepared_component(store: str, run_id: str, model: str, classifier_url: str,
                             max_failure_rate: float,
                             max_carry_rate: float, job_timeout: float, concurrency: int,
                             classifier_backup_url: str, max_attempts: int, classifier_timeout: float, llm_timeout: float,
                             parser: str):
    return dsl.ContainerSpec(image=IMAGE, command=["python", "-m", "careergraph_jobs"],
        args=["--store", store, "parse", "--run-id", run_id, "--parse-run-id", run_id, "--model", model,
              "--classifier-url", classifier_url, "--max-failure-rate", max_failure_rate,
              "--max-carry-rate", max_carry_rate, "--job-timeout", job_timeout,
              "--concurrency", concurrency, "--backup-url", classifier_backup_url,
              "--max-attempts", max_attempts, "--classifier-timeout", classifier_timeout,
              "--llm-timeout", llm_timeout, "--parser", parser])


@dsl.container_component
def publish_parsed_component(store: str, run_id: str, project: str):
    # The parse step uses the preprocessing run ID as its parsing run ID, so the
    # release is built from exactly the parse that just finished.
    return dsl.ContainerSpec(image=IMAGE, command=["python", "-m", "careergraph_jobs"],
        args=["--store", store, "publish-parsed", "--parse-run-id", run_id, "--project", project])


@dsl.pipeline(name="careergraph-preprocess-parse",
              description="Prepare Tracker JDs, parse the finalized queue, then publish the app release")
def preprocess_parse_pipeline(store: str, tracker_run_id: str, run_id: str, model: str,
                              project: str, classifier_url: str,
                              max_failure_rate: float = 0.05, max_carry_rate: float = 0.2,
                              job_timeout: float = 300.0, concurrency: int = 4,
                              classifier_backup_url: str = "", max_attempts: int = 3,
                              classifier_timeout: float = 30.0, llm_timeout: float = 60.0,
                              parser: str = "union"):
    finalized = preprocessing_tasks(store, tracker_run_id, run_id)
    parsed = parse_prepared_component(store=store, run_id=run_id, model=model,
        classifier_url=classifier_url,
        max_failure_rate=max_failure_rate, max_carry_rate=max_carry_rate,
        job_timeout=job_timeout, concurrency=concurrency, classifier_backup_url=classifier_backup_url,
        max_attempts=max_attempts, classifier_timeout=classifier_timeout, llm_timeout=llm_timeout,
        parser=parser).after(finalized)
    parsed.set_env_variable("OPENAI_BASE_URL", vertex_openai_url())
    parsed.set_memory_limit("4Gi")
    # Runs only when parsing succeeded (a degraded batch fails the parse task), so
    # live/current.json never moves to a release built from a bad batch.
    publish_parsed_component(store=store, run_id=run_id, project=project).after(parsed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--output", required=True)
    cli.add_argument("--mode", choices=("preprocess", "full", "preprocess-parse"), default="preprocess")
    args = cli.parse_args()
    if not IMAGE:
        cli.error("Set JOB_PIPELINE_IMAGE to the Artifact Registry image URI")
    compiler.Compiler().compile({"preprocess": preprocess_pipeline, "full": full_pipeline,
                                "preprocess-parse": preprocess_parse_pipeline}[args.mode],
                                package_path=args.output)
