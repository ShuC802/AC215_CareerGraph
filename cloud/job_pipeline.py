"""Compile the daily Vertex pipeline spec.

collect -> state -> parse -> publish. Each step is one container run of the job-pipeline image.
"""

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
def collect_component(store: str, run_id: str, workers: int, providers: str):
    return dsl.ContainerSpec(image=IMAGE, command=["python", "-m", "careergraph_jobs"],
        args=["--store", store, "collect", "--run-id", run_id, "--workers", workers, "--providers", providers])


@dsl.container_component
def state_component(store: str, run_id: str, accept_degraded: str):
    return dsl.ContainerSpec(image=IMAGE, command=["python", "-m", "careergraph_jobs"],
        args=["--store", store, "state", "--run-id", run_id, "--accept-degraded", accept_degraded])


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


@dsl.pipeline(name="careergraph-daily",
              description="Collect today's jobs, update the ledger, parse, then publish the app release")
def daily_pipeline(store: str, run_id: str, model: str, project: str, classifier_url: str,
                   max_failure_rate: float = 0.05, max_carry_rate: float = 0.2,
                   job_timeout: float = 300.0, concurrency: int = 8,
                   classifier_backup_url: str = "", max_attempts: int = 3,
                   classifier_timeout: float = 30.0, llm_timeout: float = 60.0,
                   parser: str = "v6", collect_workers: int = 6, accept_degraded: str = "",
                   providers: str = ""):
    collected = collect_component(store=store, run_id=run_id, workers=collect_workers, providers=providers)
    collected.set_cpu_limit("2").set_memory_limit("2Gi")
    queued = state_component(store=store, run_id=run_id, accept_degraded=accept_degraded).after(collected)
    parsed = parse_prepared_component(store=store, run_id=run_id, model=model,
        classifier_url=classifier_url,
        max_failure_rate=max_failure_rate, max_carry_rate=max_carry_rate,
        job_timeout=job_timeout, concurrency=concurrency, classifier_backup_url=classifier_backup_url,
        max_attempts=max_attempts, classifier_timeout=classifier_timeout, llm_timeout=llm_timeout,
        parser=parser).after(queued)
    parsed.set_env_variable("OPENAI_BASE_URL", vertex_openai_url())
    parsed.set_memory_limit("4Gi")
    # Runs only when parsing succeeded (a degraded batch fails the parse task), so
    # live/current.json never moves to a release built from a bad batch.
    publish_parsed_component(store=store, run_id=run_id, project=project).after(parsed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--output", required=True)
    args = cli.parse_args()
    if not IMAGE:
        cli.error("Set JOB_PIPELINE_IMAGE to the Artifact Registry image URI")
    compiler.Compiler().compile(daily_pipeline, package_path=args.output)
