# Reproduce the Vertex AI line-classifier training run

This wrapper runs the committed `src/line-classifier` model 3 experiment on a Vertex AI
CustomJob. It uses the same code, data splits, labels, seed, and five-epoch selection rule as
the local experiment. The container contains the five input files in `data/labels/lines/`;
`manifest.json` records their SHA-256 hashes. It writes the model, predictions, metrics,
held-out evaluation, and manifest to a unique GCS directory. W&B receives epoch history,
validation and test metrics, and a model artifact. It reads the W&B key from Secret Manager;
the key must never be passed as a job argument or committed to the repository.

## Completed full run (November 11, 2026)

| Item | Value |
| --- | --- |
| Vertex project / region | `ms3-run-513900` / `us-central1` |
| CustomJob | `4745518925947600896` (`JOB_STATE_SUCCEEDED`) |
| Source commit | `8191bd4ad8ff6440c0caa1cbd40e11cc3ef45f83` |
| Training image | `us-central1-docker.pkg.dev/ms3-run-513900/ms3/line-classifier-train@sha256:61b37cc4c4ae7de7772df589bc96f3fcdb77fb436aca839acabbbaeca733a829` (tag `8191bd4`) |
| Worker | `n1-standard-4`, one `NVIDIA_TESLA_T4`, one replica |
| Data and output | `gs://ms3_data_ingestion/careergraph/ml/line-classifier/runs/20261111T212746Z-transformer-full/` |
| W&B | [20261111T212808Z-transformer](https://forge.coreweave.com/wandb/jasperrrliu-harvard-university/ms3-run/runs/rbj0y7z7) |
| Result | Five epochs; best validation epoch 4; held-out F1 `0.9313`, precision `0.9414`, recall `0.9215` |

The historical image did **not** set `LD_LIBRARY_PATH`. That run succeeded because its
CustomJob overrode the container command with `/usr/bin/env` and passed
`LD_LIBRARY_PATH=/usr/local/nvidia/lib64` before `/app/.venv/bin/python`.
The default command of that historical image fails the full-training GPU check. Its exact
command and args are retained in the Vertex CustomJob spec. Do not relabel the historical
run as a run of the fixed image. The base model's upstream `main` revision is
`5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` (last upstream commit in 2024);
the historical run supplied the model name without an explicit revision. The recipe below
pins that revision for future runs.

The fixed image was built from commit `a1a26918fdf5dc2577460840cb66fdd1d93a193d`
as `us-central1-docker.pkg.dev/ms3-run-513900/ms3/line-classifier-train@sha256:1c00c2d7aa9b9f67c6b4b71782ea5526dccc69ae9dc11bc21dfe05b1fb04234f`.
Its GPU smoke CustomJob `3524621214465130496` succeeded without a command override.
The log reports `device: cuda`; its GCS `manifest.json` contains five data hashes and the
pinned BGE revision. The one-epoch smoke [W&B run](https://forge.coreweave.com/wandb/jasperrrliu-harvard-university/ms3-run/runs/bipojskm)
synced successfully. Its outputs are under
`gs://ms3_data_ingestion/careergraph/ml/line-classifier/runs/20261111T222950Z-transformer-repro-smoke/`.
This smoke verifies the new recipe, not the historical full-run test score.

## Run from a clean checkout

Prerequisites: permission to create Vertex CustomJobs and act as
`careergraph-trainer@ms3-run-513900.iam.gserviceaccount.com`; that service account needs
GCS object-write access and Secret Manager access to
`projects/ms3-run-513900/secrets/wandb-api-key`. Cloud Build needs Artifact Registry
write access. The project needs one available T4 training GPU in `us-central1`.

Check out the committed training branch in Cloud Shell. Build from the repository root,
after confirming the working tree is clean. The lockfile fixes the Python training
dependencies; the resulting Artifact Registry digest identifies the exact built image.

```bash
PROJECT=ms3-run-513900
REGION=us-central1
SOURCE_COMMIT="$(git rev-parse HEAD)"
IMAGE_REPO="${REGION}-docker.pkg.dev/${PROJECT}/ms3/line-classifier-train"
IMAGE="${IMAGE_REPO}:${SOURCE_COMMIT}"
git status --short
gcloud builds submit . --project="$PROJECT" \
  --config=cloud/line_classifier_train/cloudbuild.yaml \
  --substitutions="_IMAGE=$IMAGE"
gcloud artifacts docker images describe "$IMAGE" --project="$PROJECT" \
  --format='value(image_summary.digest)'
```

Record the returned `sha256:...` digest and use `IMAGE_REPO@sha256:...` as
`PINNED_IMAGE` below. Do not use a mutable tag for an archival reproduction.
Each attempt gets a new `RUN_ID` and GCS directory. The following is the **short GPU
smoke test**, which trains on 300 training and 300 validation lines for one epoch;
its metrics are not comparable with the full run.

```bash
PINNED_IMAGE="${IMAGE_REPO}@sha256:REPLACE_WITH_DIGEST"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-transformer-smoke"
TRAINER_SERVICE_ACCOUNT="careergraph-trainer@${PROJECT}.iam.gserviceaccount.com"
gcloud ai custom-jobs create --project="$PROJECT" --region="$REGION" \
  --display-name="line-classifier-${RUN_ID}" \
  --service-account="$TRAINER_SERVICE_ACCOUNT" \
  --worker-pool-spec="machine-type=n1-standard-4,accelerator-type=NVIDIA_TESLA_T4,accelerator-count=1,replica-count=1,container-image-uri=$PINNED_IMAGE" \
  --args="--model,transformer,--smoke,--output-uri,gs://ms3_data_ingestion/careergraph/ml/line-classifier/runs/${RUN_ID},--wandb-secret-resource,projects/${PROJECT}/secrets/wandb-api-key/versions/latest,--source-commit,${SOURCE_COMMIT}"
```

Inspect the Vertex Job log for `device: cuda` and `JOB_STATE_SUCCEEDED`, the GCS
`manifest.json`, and the W&B run. When a new **full five-epoch run** is needed,
use a fresh output directory and the same pinned image:

```bash
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-transformer-full"
gcloud ai custom-jobs create --project="$PROJECT" --region="$REGION" \
  --display-name="line-classifier-${RUN_ID}" \
  --service-account="$TRAINER_SERVICE_ACCOUNT" \
  --worker-pool-spec="machine-type=n1-standard-4,accelerator-type=NVIDIA_TESLA_T4,accelerator-count=1,replica-count=1,container-image-uri=$PINNED_IMAGE" \
  --args="--model,transformer,--output-uri,gs://ms3_data_ingestion/careergraph/ml/line-classifier/runs/${RUN_ID},--wandb-secret-resource,projects/${PROJECT}/secrets/wandb-api-key/versions/latest,--source-commit,${SOURCE_COMMIT}"
```

The training wrapper refuses a full transformer run if CUDA is unavailable. The
Dockerfile adds `/usr/local/nvidia/lib64` to `LD_LIBRARY_PATH` so PyTorch can find
the driver libraries mounted by Vertex AI. The BGE base model is loaded at the
pinned Hugging Face commit recorded in the run manifest.

For the historical run, read `manifest.json` and `eval/report.json` in the GCS
directory above; the fine-tuned model folder contains `encoder/`, `head.pt`,
`model.pt`, `metrics.json`, and `predictions.jsonl`. The exported `encoder/` and
`head.pt` can be used for inference without another Hugging Face download or
another training run. GPU kernels may produce small numerical differences on a
new run, so verify the input hashes, configuration, completion status, and
comparable metrics rather than expecting byte-identical weights.
