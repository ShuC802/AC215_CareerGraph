# Vertex AI line classifier training

This is a training wrapper around the committed `src/line-classifier` code. It does not alter
the teammate's feature, label, or model logic. The container includes the committed line rows,
LLM labels, preferred-label corrections, and human-reviewed test gold. The wrapper trains one
model, runs the existing held-out evaluator, and writes model files, predictions, metrics,
errors, and a data-hash manifest to a unique GCS run directory. It also logs the run and model
artifact to W&B. Smoke runs use 300 train and 300 validation lines, skip test evaluation, and
must not be compared with the final metrics.

W&B entity: `jasperrrliu-harvard-university`; project: `ms3-run`. The W&B API key is read at
runtime from Secret Manager. Do not put it in source, the image, shell history, or the CustomJob
arguments. The training service account needs GCS object write and Secret Manager secret
access. The submitter needs permission to create Vertex AI CustomJobs and act as that service
account. Cloud Build needs permission to push to the `ms3` Artifact Registry repository.

Build the image from the repository root in Cloud Shell, after checking out the training branch:

```bash
PROJECT=ms3-run-513900
REGION=us-central1
SOURCE_COMMIT=$(git rev-parse --short=12 HEAD)
IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/ms3/line-classifier-train:${SOURCE_COMMIT}"
gcloud builds submit . --project="$PROJECT" \
  --config=cloud/line_classifier_train/cloudbuild.yaml \
  --substitutions="_IMAGE=$IMAGE"
```

The following is the smoke-test job shape. Use a new `RUN_ID` for each run, and replace
`TRAINER_SERVICE_ACCOUNT` with the service account prepared for this training job. Confirm
GPU quota and the smoke result before changing `--smoke` to a full GPU run.

```bash
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-transformer-smoke"
TRAINER_SERVICE_ACCOUNT="careergraph-trainer@${PROJECT}.iam.gserviceaccount.com"
gcloud ai custom-jobs create --project="$PROJECT" --region="$REGION" \
  --display-name="line-classifier-${RUN_ID}" \
  --service-account="$TRAINER_SERVICE_ACCOUNT" \
  --worker-pool-spec="machine-type=n1-standard-4,replica-count=1,container-image-uri=$IMAGE" \
  --args="--model,transformer,--smoke,--output-uri,gs://ms3_data_ingestion/careergraph/ml/line-classifier/runs/${RUN_ID},--wandb-secret-resource,projects/${PROJECT}/secrets/wandb-api-key/versions/latest,--source-commit,${SOURCE_COMMIT}"
```

For a full transformer run, use one T4 GPU with a compatible N1 machine, omit `--smoke`, and
give the run a new GCS output URI. The wrapper refuses full transformer training if no GPU is
visible. Model 1 (`--model tfidf`) and model 2 (`--model embed`) can run on CPU. Model 2 may
still take time because it computes frozen BGE embeddings and grouped cross-validation.

The training image downloads the base BGE model at runtime. If the Vertex training environment
cannot reach Hugging Face, add a pinned copy of the base model to the image or GCS before
submitting the full run. The Docker image itself has not yet been built or tested in Cloud Build.
