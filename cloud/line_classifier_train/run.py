"""Run the committed line-classifier experiment on Vertex AI and preserve its outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/labels/lines"
DATA_FILES = ("lines.jsonl", "extra_lines.jsonl", "labels_llm.jsonl",
              "labels_llm_fix.jsonl", "test_draft.csv")
BASE_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"


def training_command(model: str, output: Path, smoke: bool) -> list[str]:
    common = [sys.executable, str(ROOT / "src/line-classifier")]
    if model == "tfidf":
        if smoke:
            raise ValueError("Smoke mode is only supported for the transformer")
        return [common[0], common[1] + "/train.py", "--C", "4", "--features",
                "text,heading,simple", "--extra", "300", "--cv", "--out", str(output)]
    if model == "embed":
        if smoke:
            raise ValueError("Smoke mode is only supported for the transformer")
        return [common[0], common[1] + "/train_embed.py", "--extra", "300", "--sweep",
                "--input", "separate", "--head", "mlp", "--grid", "0.1,0.3,1,3",
                "--out", str(output)]
    if model == "transformer":
        command = [common[0], common[1] + "/train_transformer.py", "--extra", "300",
                   "--epochs", "5", "--seed", "1", "--base-revision", BASE_REVISION,
                   "--out", str(output)]
        if smoke:
            command += ["--limit", "300", "--epochs", "1"]
        return command
    raise ValueError(f"Unknown model: {model}")


def data_hashes() -> dict[str, str]:
    return {name: hashlib.sha256((DATA / name).read_bytes()).hexdigest() for name in DATA_FILES}


def load_wandb_key(secret_resource: str) -> None:
    if not secret_resource:
        return
    from google.cloud import secretmanager

    secret = secretmanager.SecretManagerServiceClient().access_secret_version(
        request={"name": secret_resource})
    os.environ["WANDB_API_KEY"] = secret.payload.data.decode("utf-8").strip()


def upload_folder(local: Path, gcs_uri: str) -> None:
    from google.cloud import storage

    parsed = urlparse(gcs_uri)
    if parsed.scheme != "gs" or not parsed.netloc:
        raise ValueError("--output-uri must be a gs:// bucket/prefix URI")
    bucket = storage.Client().bucket(parsed.netloc)
    prefix = parsed.path.strip("/")
    for path in sorted(local.rglob("*")):
        if path.is_file():
            destination = "/".join(part for part in (prefix, path.relative_to(local).as_posix()) if part)
            bucket.blob(destination).upload_from_filename(path)
            print(f"Uploaded gs://{parsed.netloc}/{destination}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("tfidf", "embed", "transformer"), required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output-uri", required=True, help="Unique GCS directory for this run")
    parser.add_argument("--wandb-entity", default="jasperrrliu-harvard-university")
    parser.add_argument("--wandb-project", default="ms3-run")
    parser.add_argument("--wandb-secret-resource", default="")
    parser.add_argument("--source-commit", default="unknown")
    args = parser.parse_args()

    if args.smoke and args.model != "transformer":
        parser.error("--smoke currently supports only --model transformer")
    if not args.wandb_secret_resource and not os.environ.get("WANDB_API_KEY"):
        parser.error("Provide --wandb-secret-resource or WANDB_API_KEY")
    if not args.output_uri.startswith("gs://"):
        parser.error("--output-uri must start with gs://")
    if args.model == "transformer" and not args.smoke:
        import torch
        if not torch.cuda.is_available():
            parser.error("Full transformer training requires a visible GPU")
    hashes = data_hashes()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + args.model
    output = ROOT / "out/line-classifier/vertex" / run_id
    output.mkdir(parents=True)
    manifest = {"run_id": run_id, "source_commit": args.source_commit, "model": args.model,
                "smoke": args.smoke, "data_sha256": hashes, "output_uri": args.output_uri}
    if args.model == "transformer":
        manifest["base_model"] = "BAAI/bge-small-en-v1.5"
        manifest["base_revision"] = BASE_REVISION
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    load_wandb_key(args.wandb_secret_resource)
    import wandb

    with wandb.init(entity=args.wandb_entity, project=args.wandb_project,
                    name=run_id, job_type="smoke" if args.smoke else "train",
                    config=manifest) as run:
        try:
            subprocess.run(training_command(args.model, output, args.smoke), cwd=ROOT, check=True)
            model_dirs = [p for p in output.iterdir() if p.is_dir() and (p / "metrics.json").is_file()]
            if len(model_dirs) != 1:
                raise RuntimeError(f"Expected one model directory, found {len(model_dirs)}")
            model_dir = model_dirs[0]
            metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
            for epoch in metrics.get("history", []):
                run.log(epoch)
            for key, value in metrics.get("val", {}).items():
                run.summary[f"val/{key}"] = value
            if not args.smoke:
                if args.model == "transformer":
                    subprocess.run([sys.executable, str(ROOT / "src/line-classifier/export_finetuned.py"),
                                    str(model_dir)], cwd=ROOT, check=True)
                eval_dir = output / "eval"
                subprocess.run([sys.executable, str(ROOT / "src/line-classifier/evaluate.py"),
                                "--models", str(model_dir / "predictions.jsonl"),
                                "--out", str(eval_dir)], cwd=ROOT, check=True)
                report = json.loads((eval_dir / "report.json").read_text(encoding="utf-8"))
                result = report["systems"][f"model: {model_dir.name}"]
                if result["coverage"] != 1:
                    raise RuntimeError("Test predictions do not cover every held-out line")
                for key in ("precision", "recall", "f1", "ap", "kept_but_not_requirement", "missed_requirements"):
                    if key in result:
                        run.summary[f"test/{key}"] = result[key]
                artifact = wandb.Artifact(run_id, type="model", metadata=manifest)
                artifact.add_dir(str(model_dir))
                run.log_artifact(artifact)
            upload_folder(output, args.output_uri)
            run.summary["gcs_output"] = args.output_uri
        except Exception:
            run.summary["failed"] = True
            upload_folder(output, args.output_uri)
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
