"""Submit the line-classifier pipeline (prepare -> train -> evaluate) to Vertex AI and wait for it.

Run by .github/workflows/ml.yml after a merge to main that changes the training code or the
labelled lines. The evaluate step is the validation gate: it fails the run when the test F1 is
below --min-f1, so this script exits 1 and the workflow turns red. A model is only usable when
this script exits 0.

    python cloud/submit_line_classifier.py --template /tmp/line_classifier_pipeline.yaml \
        --project PROJECT --region us-central1 --pipeline-root gs://BUCKET/vertex-pipelines \
        --service-account RUNNER@PROJECT.iam.gserviceaccount.com --commit "$GITHUB_SHA"
"""

from __future__ import annotations

import argparse
import os
import re
import sys


def job_id(commit: str, attempt: str) -> str:
    """One Vertex job per commit and workflow attempt, so a re-run does not reuse a failed job."""
    commit = re.sub(r"[^a-z0-9]", "", commit.lower())[:12] or "manual"
    attempt = re.sub(r"[^0-9]", "", attempt) or "1"
    return f"line-classifier-{commit}-{attempt}"


def console_url(project: str, region: str, name: str) -> str:
    return (f"https://console.cloud.google.com/vertex-ai/locations/{region}/pipelines/runs/{name}"
            f"?project={project}")


def summary(lines: list[str]) -> None:
    text = "\n".join(lines) + "\n"
    print(text, end="", flush=True)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as stream:
            stream.write(text)


def submit(args: argparse.Namespace, aiplatform=None) -> int:
    if aiplatform is None:
        from google.cloud import aiplatform
    aiplatform.init(project=args.project, location=args.region, staging_bucket=args.pipeline_root)
    name = job_id(args.commit, args.attempt)
    job = aiplatform.PipelineJob(
        display_name=f"line-classifier-{args.commit[:7] or 'manual'}",
        template_path=args.template,
        job_id=name,
        pipeline_root=args.pipeline_root,
        parameter_values={"min_f1": args.min_f1},
        enable_caching=False,   # always retrain and re-evaluate; never reuse an old model
        labels={"source_commit": (args.commit[:12] or "manual").lower(), "trigger": "github-actions"},
    )
    job.submit(service_account=args.service_account)
    url = console_url(args.project, args.region, name)
    print(f"submitted {name}: {url}", flush=True)
    try:
        job.wait()
    except Exception as error:  # Vertex raises when any step fails, including the F1 gate
        summary(["### Line classifier retraining: FAILED",
                 f"- Required test F1: at least {args.min_f1}",
                 "- Either the model missed the required F1 (see the evaluate step log) "
                 "or another step failed. The model was **not** accepted.",
                 f"- Vertex run: {url}",
                 f"- Error: `{str(error)[:300]}`"])
        return 1
    summary(["### Line classifier retraining: PASSED",
             f"- The new model reached the required test F1 of at least {args.min_f1}.",
             f"- Source commit: `{args.commit}`",
             f"- Vertex run (model and evaluation report are its outputs): {url}"])
    return 0


def main(argv: list[str] | None = None, aiplatform=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--template", required=True, help="compiled pipeline YAML")
    parser.add_argument("--project", required=True)
    parser.add_argument("--region", default="us-central1")
    parser.add_argument("--pipeline-root", required=True, help="gs:// folder for pipeline outputs")
    parser.add_argument("--service-account", required=True, help="identity the pipeline steps run as")
    parser.add_argument("--min-f1", type=float, default=0.88, help="validation gate on the human-labelled test lines")
    parser.add_argument("--commit", default=os.environ.get("GITHUB_SHA", ""))
    parser.add_argument("--attempt", default=os.environ.get("GITHUB_RUN_ATTEMPT", "1"))
    args = parser.parse_args(argv)
    if not 0 < args.min_f1 <= 1:
        parser.error("--min-f1 must be between 0 and 1")
    return submit(args, aiplatform)


if __name__ == "__main__":
    sys.exit(main())
