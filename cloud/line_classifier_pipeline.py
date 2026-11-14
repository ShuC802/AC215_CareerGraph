"""Compile the line-classifier Vertex Pipeline spec: prepare -> train -> evaluate."""

import argparse
import os

from kfp import compiler, dsl

IMAGE = os.environ.get("LINE_CLASSIFIER_IMAGE", "")
STEPS = ["/app/.venv/bin/python", "/app/cloud/line_classifier_train/steps.py"]


@dsl.container_component
def prepare_component(prepared: dsl.Output[dsl.Artifact]):
    return dsl.ContainerSpec(image=IMAGE, command=STEPS, args=["prepare", "--out", prepared.path])


@dsl.container_component
def train_component(prepared: dsl.Input[dsl.Artifact], model: dsl.Output[dsl.Model]):
    return dsl.ContainerSpec(image=IMAGE, command=STEPS,
                             args=["train", "--prepared", prepared.path, "--out", model.path])


@dsl.container_component
def evaluate_component(prepared: dsl.Input[dsl.Artifact], model: dsl.Input[dsl.Model],
                       min_f1: float, report: dsl.Output[dsl.Artifact]):
    return dsl.ContainerSpec(image=IMAGE, command=STEPS,
                             args=["evaluate", "--prepared", prepared.path, "--model", model.path,
                                   "--out", report.path, "--min-f1", min_f1])


@dsl.pipeline(name="careergraph-line-classifier",
              description="Check the labelled lines, train model 1, and require a test F1")
def line_classifier_pipeline(min_f1: float = 0.88):
    # 0.88 is model 1's test F1 (about 0.907) minus the 0.02 that the classifier
    # README calls noise for 36 test jobs, rounded down.
    # No .after() is needed: a step runs once the folders it reads exist.
    prepared = prepare_component().outputs["prepared"]
    model = train_component(prepared=prepared).outputs["model"]
    evaluate_component(prepared=prepared, model=model, min_f1=min_f1)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", required=True)
    args = cli.parse_args()
    if not IMAGE:
        cli.error("Set LINE_CLASSIFIER_IMAGE to the Artifact Registry image URI")
    compiler.Compiler().compile(line_classifier_pipeline, package_path=args.output)
