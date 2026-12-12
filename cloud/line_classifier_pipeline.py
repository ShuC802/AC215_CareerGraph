"""Vertex AI pipeline for the v5 line classifier: prepare -> baseline -> train (T4) -> evaluate -> register.

    prepare   check the labelled data in TRAIN_DATA_URI, record hashes and counts
    baseline  first run only: the Colab-trained production model becomes MLflow version 1
    train     3 seeds on one NVIDIA T4 (n1-standard-4 class machine), ~35 minutes
    evaluate  test metrics + gate against the "production" version; a failing gate stops here
    register  new MLflow model version with alias "candidate"

Tracking: MLflow, database mlflow.db + artifacts under MLFLOW_STORE (see src/line-classifier/tracking.py).
Promotion to serving is manual: bash scripts/setup.sh promote <version>.

    LINE_CLASSIFIER_TRAIN_IMAGE=... python cloud/line_classifier_pipeline.py --output spec.yaml
    ... --submit --project P --region R --service-account SA --pipeline-root gs://... \
        --store gs://.../mlflow --data gs://.../data/v5 --models-uri gs://.../v5 [--smoke]

`bash scripts/setup.sh train` does all of this.
"""

import argparse
import os

from kfp import compiler, dsl

IMAGE = os.environ.get("LINE_CLASSIFIER_TRAIN_IMAGE", "")
STEPS = ["python", "/app/cloud/line_classifier_train/steps.py"]


@dsl.container_component
def prepare_component(data: str, prepared: dsl.Output[dsl.Artifact]):
    return dsl.ContainerSpec(image=IMAGE, command=STEPS, args=["prepare", "--data", data, "--out", prepared.path])


@dsl.container_component
def baseline_component(store: str, data: str, models_uri: str):
    return dsl.ContainerSpec(image=IMAGE, command=STEPS,
                             args=["baseline", "--store", store, "--data", data, "--models-uri", models_uri])


@dsl.container_component
def train_component(store: str, smoke: str, prepared: dsl.Input[dsl.Artifact], model: dsl.Output[dsl.Model]):
    return dsl.ContainerSpec(image=IMAGE, command=STEPS,
                             args=["train", "--store", store, "--prepared", prepared.path, "--out", model.path,
                                   "--smoke", smoke])


@dsl.container_component
def evaluate_component(store: str, prepared: dsl.Input[dsl.Artifact], model: dsl.Input[dsl.Model],
                       report: dsl.Output[dsl.Artifact]):
    return dsl.ContainerSpec(image=IMAGE, command=STEPS,
                             args=["evaluate", "--store", store, "--prepared", prepared.path, "--model", model.path,
                                   "--out", report.path])


@dsl.container_component
def register_component(store: str, report: dsl.Input[dsl.Artifact]):
    return dsl.ContainerSpec(image=IMAGE, command=STEPS, args=["register", "--store", store, "--report", report.path])


@dsl.pipeline(name="careergraph-line-classifier-v5",
              description="Train the v5 JD line classifier on a T4, gate it against production, register it in MLflow")
def line_classifier_pipeline(store: str, data: str, models_uri: str, smoke: str = ""):
    prepared = prepare_component(data=data)
    base = baseline_component(store=store, data=data, models_uri=models_uri)
    trained = train_component(store=store, smoke=smoke, prepared=prepared.outputs["prepared"]).after(base)
    trained.set_accelerator_type("NVIDIA_TESLA_T4").set_accelerator_limit(1)
    trained.set_cpu_limit("4").set_memory_limit("15G")
    evaluated = evaluate_component(store=store, prepared=prepared.outputs["prepared"], model=trained.outputs["model"])
    evaluated.set_memory_limit("8G")
    registered = register_component(store=store, report=evaluated.outputs["report"])
    # Every step reads or writes the MLflow database, so cached results would be wrong.
    for task in (prepared, base, trained, evaluated, registered):
        task.set_caching_options(False)


def submit(spec: str, a) -> str:
    from google.cloud import aiplatform

    aiplatform.init(project=a.project, location=a.region)
    job = aiplatform.PipelineJob(
        display_name="careergraph-line-classifier-v5" + ("-smoke" if a.smoke else ""),
        template_path=spec, pipeline_root=a.pipeline_root, enable_caching=False,
        parameter_values={"store": a.store, "data": a.data, "models_uri": a.models_uri, "smoke": "true" if a.smoke else ""})
    job.submit(service_account=a.service_account)
    return job.resource_name


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--output", default="line_classifier_pipeline.yaml")
    cli.add_argument("--submit", action="store_true")
    for name in ("project", "region", "service-account", "pipeline-root", "store", "data", "models-uri"):
        cli.add_argument(f"--{name}", default="")
    cli.add_argument("--smoke", action="store_true", help="12 JDs, 1 epoch, 1 seed: checks the plumbing, never registers")
    args = cli.parse_args()
    if not IMAGE:
        cli.error("Set LINE_CLASSIFIER_TRAIN_IMAGE to the training image URI")
    compiler.Compiler().compile(line_classifier_pipeline, package_path=args.output)
    print(f"compiled {args.output} (image {IMAGE})")
    if args.submit:
        missing = [n for n in ("project", "region", "service_account", "pipeline_root", "store", "data", "models_uri")
                   if not getattr(args, n)]
        if missing:
            cli.error(f"--submit needs {missing}")
        name = submit(args.output, args)
        print(f"submitted {name}")
        print(f"follow it: https://console.cloud.google.com/vertex-ai/pipelines/runs?project={args.project}")
