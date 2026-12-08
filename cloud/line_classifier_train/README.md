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

## Pipeline: prepare, train, evaluate

[`cloud/line_classifier_pipeline.py`](../line_classifier_pipeline.py) defines a three-step
Vertex AI Pipeline for this classifier. Each step is one container from the training
image above and runs one command of [`steps.py`](steps.py):

| Step | What it does | Writes |
| --- | --- | --- |
| `prepare` | Checks that no posting is in two splits and that every human-labelled line is in the test split. Records the SHA-256 of the five label files. | `manifest.json` |
| `train` | Stops unless its label files have the recorded hashes. Then runs the same model 1 command as the training wrapper (`training_command("tfidf", ...)`). | model folder |
| `evaluate` | Runs `evaluate.py` on the human-labelled test lines. Fails the run if test F1 is below `min_f1` (default `0.88`). | `report.json`, `report.md`, error lists |

The pipeline trains **model 1** (TF-IDF + logistic regression), which needs no GPU. It
does not produce the deployed model 3. The label files are part of the image, so the
steps pass the hashes of the data, not the data. The order of the steps comes from the
folders they read: no step names another step.

### Completed run (2026-11-14 04:46 UTC)

| Item | Value |
| --- | --- |
| Project / region | `ap-215` / `us-central1` |
| Pipeline run | `careergraph-line-classifier-20261113234627` (`PIPELINE_STATE_SUCCEEDED`, 8 min 3 s) |
| Run account | `line-classifier-pipeline@ap-215.iam.gserviceaccount.com` |
| Source commit | `ac5fa8e56f5755a697467b5949418f57d1af9d9c` |
| Image | `us-central1-docker.pkg.dev/ap-215/ms3/line-classifier-train@sha256:742f53286a6d192db548d9698a83a6fe0ef72c2d59a3759cf964317ee1ce6021` (Cloud Build `02b8d7e2-145c-4452-934f-b4460b2e8c15`) |
| Steps | `prepare` 2 min 54 s, `train` 4 min 36 s, `evaluate` 31 s |
| Result | Test F1 `0.9048`, precision `0.8915`, recall `0.9184` on 1,441 lines; required F1 `0.88` |
| Output | `gs://ap-215-careergraph-ms3/vertex-pipelines/37952787183/careergraph-line-classifier-20261113234627/` |

The manifest written by `prepare` holds the same five hashes as the label files of the
source commit. An earlier run of the same spec, `careergraph-line-classifier-20261113231619`,
used the project's default compute account and gave the same scores.

### Run the steps and tests locally

From the repository root. Git ignores the `out/` folder.

```bash
python cloud/line_classifier_train/steps.py prepare --out out/prepared
uv run --project src/line-classifier python cloud/line_classifier_train/steps.py train \
  --prepared out/prepared --out out/model
uv run --project src/line-classifier python cloud/line_classifier_train/steps.py evaluate \
  --prepared out/prepared --model out/model --out out/report --min-f1 0.88
python -m unittest discover -s cloud/line_classifier_train -p test_steps.py -v
```

`evaluate` exits with code 1 when F1 is below `--min-f1`; it writes the report first.
A laptop can give a slightly different score than Vertex AI (test F1 `0.9088` on an
Apple silicon Mac), because the threshold chosen on the validation lines moved between
`0.61` and `0.64` across machine types.

### Run on Vertex AI

One-time setup of the run account, already done in `ap-215`. The account can run
Vertex AI jobs and can read and write objects in one bucket. Wait a few minutes after
the grants: a run submitted about a minute after them failed with
`Permission 'aiplatform.metadataStores.get' denied`, and the same run submitted three
minutes later passed.

```bash
PROJECT=ap-215
BUCKET=gs://ap-215-careergraph-ms3
RUN_ACCOUNT="line-classifier-pipeline@${PROJECT}.iam.gserviceaccount.com"
gcloud iam service-accounts create line-classifier-pipeline --project="$PROJECT" \
  --display-name="Line classifier pipeline runs"
gcloud projects add-iam-policy-binding "$PROJECT" \
  --member="serviceAccount:${RUN_ACCOUNT}" --role="roles/aiplatform.user" --condition=None
gcloud storage buckets add-iam-policy-binding "$BUCKET" \
  --member="serviceAccount:${RUN_ACCOUNT}" --role="roles/storage.objectUser"
```

Build the image from a clean checkout, compile the spec with the image digest, and
submit one run. The person who submits needs the Service Account User role on the run
account; a project owner has it.

```bash
SOURCE_COMMIT="$(git rev-parse HEAD)"
IMAGE_REPO="us-central1-docker.pkg.dev/${PROJECT}/ms3/line-classifier-train"
git status --short
gcloud builds submit . --project="$PROJECT" --region=us-central1 \
  --config=cloud/line_classifier_train/cloudbuild.yaml \
  --substitutions="_IMAGE=${IMAGE_REPO}:${SOURCE_COMMIT}" --timeout=2400
DIGEST="$(gcloud artifacts docker images describe "${IMAGE_REPO}:${SOURCE_COMMIT}" \
  --project="$PROJECT" --format='value(image_summary.digest)')"

uv sync --locked --project src/job-pipeline --extra test --extra compile
LINE_CLASSIFIER_IMAGE="${IMAGE_REPO}@${DIGEST}" uv run --no-sync --project src/job-pipeline \
  python cloud/line_classifier_pipeline.py --output out/line_classifier_pipeline.yaml

uv run --no-sync --project src/job-pipeline python - <<'PY'
from google.cloud import aiplatform

aiplatform.init(project="ap-215", location="us-central1")
aiplatform.PipelineJob(
    display_name="line-classifier",
    template_path="out/line_classifier_pipeline.yaml",
    pipeline_root="gs://ap-215-careergraph-ms3/vertex-pipelines",
    parameter_values={"min_f1": 0.88},
    enable_caching=False,
).submit(service_account="line-classifier-pipeline@ap-215.iam.gserviceaccount.com")
PY
```

The Python client signs in with Application Default Credentials
(`gcloud auth application-default login`). `enable_caching=False` makes every step run
again; without it, a second run with the same image reuses the first run's results.
The submit call prints a console link. Each step writes its folder under the pipeline
root; read the score with `gcloud storage cat <report folder>/report.json`.

### Known limits

- The pipeline trains model 1. Model 3 needs a GPU step and `export_finetuned.py`.
- New labels reach the pipeline only through a new image, because `train.py` reads its
  label files from a fixed folder.
- Most of a run is start-up: each step starts a machine and pulls the 3.2 GB image. The
  model fit itself takes about 20 seconds.
- `evaluate` reads the human-labelled test set on every run. Do not tune the model
  against the bar.
- Nothing starts the pipeline automatically.
