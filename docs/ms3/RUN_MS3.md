# Milestone 3: Skill Prediction Workflow (Vertex AI Job and Pipeline, Cloud Run API, Cloud Logging)

This guide documents the completed AC215 Milestone 3 workflow for experimental skill prediction (`src/skill-factor/` and `/experimental/skill-predictions`), alongside exact reproduction commands, cloud resource IDs, screenshots, and log inspection instructions.

The method is co-occurrence counting: for every pair of skills it counts how often they appear in the same posting, then uses those counts to rank the skills a posting does not list. A frequency baseline, which ignores the other skills, is the comparison. Teammates' Tracker preprocessing pipeline ([../../cloud/README.md](../../cloud/README.md)) and line-classifier training/serving workflows ([../../cloud/line_classifier_train/README.md](../../cloud/line_classifier_train/README.md), [../../cloud/line_classifier_serve/README.md](../../cloud/line_classifier_serve/README.md)) remain preserved without modification.

---

## 1. Milestone 3 Requirement-to-Evidence Checklist

Status labels strictly distinguish **Completed** (executed and verified in cloud/tests), **Implemented** (code/config committed), **Submitted / Running** (none remaining), and **Blocked** items.

| MS3 Requirement | Status | Concrete Evidence & Cloud Identifiers |
|---|---|---|
| **1. Method and result** | **Completed** | Co-occurrence counting and a frequency baseline, in `src/skill-factor/skill_factor/models.py` and `evaluate.py`. 15-fold employer-grouped cross-validation on 232 postings: masked log loss `0.2489` for counting vs. `0.2784` for frequency (paired difference `-0.0295`, 95% interval `[-0.0364, -0.0229]`); Recall@3 `0.6759` vs. `0.6167` (`+0.0592`, `[+0.0410, +0.0782]`). Held-out test split: `0.2345` vs. `0.2603`. Two factor models were tested earlier and removed because they did not beat counting. |
| **2. Small-dataset end-to-end cloud validation before full run** | **Completed** | Vertex CustomJob `820908927624413184` (`ms3-small-custom-v1`, `JOB_STATE_SUCCEEDED`, W&B `k8tviz5b`) and 3-step Vertex Pipeline `careergraph-skill-factor-pipeline-20261112121129` (`2751268982240575488`, `ms3-small-pipeline-v1`, `PIPELINE_STATE_SUCCEEDED`, W&B `4f0h746g` & `bg8w5vrb`). |
| **3. Experiment tracking in Weights & Biases** | **Completed** | Entity/project `kangpingliu-harvard-university/careergraph-ms3` on `https://forge.coreweave.com/wandb/kangpingliu-harvard-university/careergraph-ms3` (6 finished cloud runs; full runs `7x18rjsd`, `gqzjux9q`, `g582wyj9`; optimization histories, validation/test/CV metrics, `cloud_ml_job_id`, `vertex_pipeline_job_id`, and `model` artifacts logged). Screenshot: `docs/ms3/wandb-run-7x18rjsd.png`. |
| **4. Reproducible serverless training on Vertex AI** | **Completed** | GCP project `ap-215` (`us-central1`), Cloud Build `d73a882c-c35e-4a2d-a574-99cb8d5fa764`, immutable image `us-central1-docker.pkg.dev/ap-215/ms3/skill-factor-train@sha256:29ad83793cefef8d93e6ad5ab7e6d2c79ac4c1e010541b3d70b3dcd132009215`, full CustomJob `projects/37952787183/locations/us-central1/customJobs/2142152468304232448` (`JOB_STATE_SUCCEEDED`), artifacts in `gs://ap-215-careergraph-ms3/careergraph/ml/skill-factor/runs/ms3-full-custom-v1/`. |
| **5. Automated Vertex AI Pipeline (`preprocess -> train -> evaluate`)** | **Completed** | Compiled spec archived at `gs://ap-215-careergraph-ms3/careergraph/specs/skill_factor_pipeline.yaml`; full PipelineJob `projects/37952787183/locations/us-central1/pipelineJobs/careergraph-skill-factor-pipeline-20261112123121` (`2457127631577939968`, `PIPELINE_STATE_SUCCEEDED`), artifacts in `gs://ap-215-careergraph-ms3/careergraph/ml/skill-factor/runs/ms3-full-pipeline-v1/`. Screenshot: `docs/ms3/vertex-pipeline-run.png`. |
| **6. Tested API deployed on Cloud Run (accessible to teaching staff)** | **Completed** | Cloud Build `293764cf-bd22-4fa8-9278-c90daf449ecf`, immutable image `us-central1-docker.pkg.dev/ap-215/ms3/careergraph-api@sha256:3a2356afb6060786ffa5058618466d9c026907bacb7ea780e95afc808e03b2c0`, Cloud Run service `https://careergraph-skill-api-qqadfvuesq-uc.a.run.app` (`careergraph-skill-api-00001-4vt`, `roles/run.invoker` granted to `allUsers`). Screenshot: `docs/ms3/curl-skill-predictions.png`. |
| **7. Cloud Logging enabled, verified, and documented** | **Completed** | Structured JSON logs (`jsonPayload.component="careergraph-skill-factor-api"`, `message="skill_prediction_completed"`, `model_version`, `duration_ms`, ternary counts) verified in Google Cloud Logging (`logging.googleapis.com`) under `resource.type="cloud_run_revision"`. Screenshot: `docs/ms3/cloud-logging-entries.png`. |
| **8. Preserve existing résumé ranking & teammates' classifier work** | **Completed** | Skill prediction isolated under `/experimental/skill-predictions` (`src/api-service/skill_predictions.py`); all 7 offline test suites pass (`251 passed, 0 failed`), including `test_existing_resume_ranking_endpoints_remain_unchanged`. |

---

## 2. Evidence Screenshots

All four are captures of the live pages or a terminal, taken on November 13, 2026. They show the runs of November 12, which used an earlier version of this code that also fitted two factor models (see Known Limits).

### 2.1 Training run tracked in Weights & Biases

Run `ms3-full-custom-v1` (`7x18rjsd`) in project `kangpingliu-harvard-university/careergraph-ms3`. The two training curves belong to the factor models of the earlier version; counting has no iterative training:

![W&B run page for ms3-full-custom-v1](./wandb-run-7x18rjsd.png)

### 2.2 Deployed Cloud Run service answering a request

A `curl` call to the public `/experimental/skill-predictions` endpoint and its JSON response:

![curl request and JSON response from the deployed service](./curl-skill-predictions.png)

### 2.3 Vertex AI Pipeline run

Run `careergraph-skill-factor-pipeline-20261112123121` with its three completed steps:

![Vertex AI pipeline run with three completed steps](./vertex-pipeline-run.png)

### 2.4 Cloud Logging entry

Logs Explorer filtered to the service, with one `skill_prediction_completed` entry expanded:

![Logs Explorer entry for the skill API](./cloud-logging-entries.png)

---

## 3. Cloud Resource & Configuration Summary

- **GCP Project / Region:** `ap-215` (`37952787183`) / `us-central1`
- **Artifact Storage Bucket:** `gs://ap-215-careergraph-ms3`
  - Dataset & split metadata: `gs://ap-215-careergraph-ms3/careergraph/ml/skill-factor/runs/<run_id>/preprocessed/{prepared_dataset.json,split_metadata.json}`
  - Trained bundle & tuning records: `gs://ap-215-careergraph-ms3/careergraph/ml/skill-factor/runs/<run_id>/trained/{skill_factor_bundle.json,train_manifest.json,tuning_records.json}`
  - Held-out & CV evaluation reports: `gs://ap-215-careergraph-ms3/careergraph/ml/skill-factor/runs/<run_id>/evaluated/{evaluation_report.json,comparison_summary.md}`
  - Compiled KFP pipeline specs: `gs://ap-215-careergraph-ms3/careergraph/specs/skill_factor_pipeline.yaml`
- **W&B Secret (Regional `us-central1`):** `projects/ap-215/secrets/wandb-api-key/versions/latest` (never passed on CLI or stored in Git)
- **Vertex AI CustomJob Spec:** `n1-standard-4` CPU worker (4 vCPU, 15 GiB RAM), 1 replica, no GPU required (the full run, including 15-fold cross-validation, needs about 2 seconds of compute on a laptop; the job provides a fixed environment and a record, not speed).
- **Vertex AI Pipeline Spec:** 3 sequential container tasks (`preprocess-skill-matrix-component` $\rightarrow$ `train-skill-factor-component` $\rightarrow$ `evaluate-skill-factor-component`), each bounded at `2` vCPU / `4Gi` RAM with execution caching disabled (`enable_caching=False`).
- **Cloud Run Service Spec:** `careergraph-skill-api` (`us-central1`), `1` vCPU, `1Gi` RAM, `minInstanceCount=0`, `maxInstanceCount=2`, `SKILL_FACTOR_MODEL_URI=gs://ap-215-careergraph-ms3/careergraph/ml/skill-factor/runs/ms3-full-custom-v1/trained/skill_factor_bundle.json`, public `allUsers` `roles/run.invoker`.

---

## 4. Local Testing & Offline Reproduction

Run all 7 offline test suites and compile both Vertex AI pipeline definitions from the repository root (`uv` with Python 3.12, zero cloud credentials required):

```bash
uv sync --locked --project src/api-service --group dev --python 3.12
uv sync --locked --project src/skill-factor --extra compile --group dev --python 3.12
uv sync --locked --project src/job-pipeline --extra test --extra compile --python 3.12

uv run --no-sync --project src/skill-factor python -m pytest -v src/skill-factor/tests
uv run --no-sync --project src/job-pipeline python -m pytest -q src/job-pipeline/tests
for suite in api-service resume-extractor jd-parser matcher recommender; do
  uv run --no-sync --project src/api-service python -m pytest -q "src/$suite/tests"
done
```

Run the full evaluation, including 3-seed 5-fold cross-validation, locally without W&B or GCP:

```bash
PYTHONPATH=src/skill-factor:src/job-pipeline \
  uv run --no-sync --project src/skill-factor python -m skill_factor run-all \
  --store /tmp/skill-factor-local \
  --run-id local-repro \
  --cv \
  --export-bundle /tmp/skill-factor-local/skill_factor_bundle.json
```

---

## 5. Reproducing Vertex AI Training & Vertex AI Pipeline Runs

### 5.0 One-Time Project Setup

The runs in this guide used a project that already had the resources below. The original setup
used the REST API and client libraries; the `gcloud` commands here are the equivalent steps and
have not been run as written. `RUNTIME_SA` is the service account the Vertex jobs run as.

```bash
PROJECT=ap-215
REGION=us-central1
RUNTIME_SA=REPLACE_WITH_RUNTIME_SERVICE_ACCOUNT

gcloud services enable aiplatform.googleapis.com artifactregistry.googleapis.com \
  cloudbuild.googleapis.com run.googleapis.com secretmanager.googleapis.com \
  logging.googleapis.com storage.googleapis.com --project="$PROJECT"

gcloud storage buckets create gs://ap-215-careergraph-ms3 --project="$PROJECT" \
  --location="$REGION" --uniform-bucket-level-access
gcloud storage buckets add-iam-policy-binding gs://ap-215-careergraph-ms3 \
  --member="serviceAccount:${RUNTIME_SA}" --role="roles/storage.objectAdmin"

gcloud artifacts repositories create ms3 --project="$PROJECT" --location="$REGION" \
  --repository-format=docker

# Reads the W&B key from the environment; never put the key in a file or a command argument.
printf '%s' "$WANDB_API_KEY" | gcloud secrets create wandb-api-key --project="$PROJECT" \
  --replication-policy=user-managed --locations="$REGION" --data-file=-
gcloud secrets add-iam-policy-binding wandb-api-key --project="$PROJECT" \
  --member="serviceAccount:${RUNTIME_SA}" --role="roles/secretmanager.secretAccessor"
```

### 5.1 Build and Pin the Training Image

```bash
PROJECT=ap-215
REGION=us-central1
SOURCE_COMMIT="$(git rev-parse HEAD)"
TRAIN_TAG="${REGION}-docker.pkg.dev/${PROJECT}/ms3/skill-factor-train:${SOURCE_COMMIT}"

gcloud builds submit . --project="$PROJECT" --region="$REGION" \
  --config=cloud/skill_factor_train/cloudbuild.yaml \
  --substitutions="_IMAGE=$TRAIN_TAG"

TRAIN_DIGEST="$(gcloud artifacts docker images describe "$TRAIN_TAG" \
  --project="$PROJECT" --format='value(image_summary.digest)')"
PINNED_TRAIN_IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/ms3/skill-factor-train@${TRAIN_DIGEST}"
```

### 5.2 Small-Dataset Validation Run (`--smoke`) Then Full Comparison (`--cv`) on Vertex AI CustomJob

```bash
# 1. Small-dataset validation CustomJob
uv run --no-sync --project src/skill-factor python cloud/skill_factor_train/submit_vertex_job.py \
  --project "$PROJECT" \
  --region "$REGION" \
  --staging-bucket "gs://ap-215-careergraph-ms3/vertex-staging" \
  --image-uri "$PINNED_TRAIN_IMAGE" \
  --store "gs://ap-215-careergraph-ms3/careergraph/ml/skill-factor" \
  --run-id "$(date -u +%Y%m%dT%H%M%SZ)-small-custom" \
  --source-commit "$SOURCE_COMMIT" \
  --wandb-entity "kangpingliu-harvard-university" \
  --wandb-project "careergraph-ms3" \
  --wandb-secret-resource "projects/${PROJECT}/secrets/wandb-api-key/versions/latest" \
  --smoke --sync

# 2. Full 232-posting + 15-fold CV CustomJob
uv run --no-sync --project src/skill-factor python cloud/skill_factor_train/submit_vertex_job.py \
  --project "$PROJECT" \
  --region "$REGION" \
  --staging-bucket "gs://ap-215-careergraph-ms3/vertex-staging" \
  --image-uri "$PINNED_TRAIN_IMAGE" \
  --store "gs://ap-215-careergraph-ms3/careergraph/ml/skill-factor" \
  --run-id "$(date -u +%Y%m%dT%H%M%SZ)-full-custom" \
  --source-commit "$SOURCE_COMMIT" \
  --wandb-entity "kangpingliu-harvard-university" \
  --wandb-project "careergraph-ms3" \
  --wandb-secret-resource "projects/${PROJECT}/secrets/wandb-api-key/versions/latest" \
  --cv --sync
```

### 5.3 Compile and Submit the 3-Step Vertex AI Pipeline (`preprocess -> train -> evaluate`)

```bash
uv run --no-sync --project src/skill-factor python cloud/skill_factor_pipeline.py \
  --image-uri "$PINNED_TRAIN_IMAGE" \
  --output /tmp/skill_factor_pipeline.yaml \
  --gcs-spec-uri "gs://ap-215-careergraph-ms3/careergraph/specs/skill_factor_pipeline.yaml" \
  --submit \
  --project "$PROJECT" \
  --region "$REGION" \
  --pipeline-root "gs://ap-215-careergraph-ms3/vertex-pipelines" \
  --store "gs://ap-215-careergraph-ms3/careergraph/ml/skill-factor" \
  --run-id "$(date -u +%Y%m%dT%H%M%SZ)-full-pipeline" \
  --source-commit "$SOURCE_COMMIT" \
  --wandb-entity "kangpingliu-harvard-university" \
  --wandb-project "careergraph-ms3" \
  --wandb-secret-resource "projects/${PROJECT}/secrets/wandb-api-key/versions/latest" \
  --cv --sync
```

---

## 6. Deploying & Querying the Cloud Run API

### 6.1 Build and Deploy the API Container

```bash
API_TAG="${REGION}-docker.pkg.dev/${PROJECT}/ms3/careergraph-api:${SOURCE_COMMIT}"

gcloud builds submit . --project="$PROJECT" --region="$REGION" \
  --config=cloud/api_service/cloudbuild.yaml \
  --substitutions="_IMAGE=$API_TAG"

API_DIGEST="$(gcloud artifacts docker images describe "$API_TAG" \
  --project="$PROJECT" --format='value(image_summary.digest)')"
PINNED_API_IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/ms3/careergraph-api@${API_DIGEST}"

uv run --no-sync --project src/skill-factor python cloud/api_service/deploy_cloud_run.py deploy \
  --project "$PROJECT" \
  --region "$REGION" \
  --service careergraph-skill-api \
  --image-uri "$PINNED_API_IMAGE" \
  --model-uri "gs://ap-215-careergraph-ms3/careergraph/ml/skill-factor/runs/ms3-full-custom-v1/trained/skill_factor_bundle.json" \
  --allow-unauthenticated
```

### 6.2 Test the Live Deployed Cloud Run Service (No Credentials Needed)

```bash
SERVICE_URL="https://careergraph-skill-api-qqadfvuesq-uc.a.run.app"

# Health check
curl -sS "${SERVICE_URL}/health"

# Model version, vocabulary, and Vertex/W&B provenance
curl -sS "${SERVICE_URL}/experimental/skill-predictions/model" | python3 -m json.tool

# Predict unknown skills preserving observed_present (1), observed_absent (0), and unknown (-1)
curl -sS -X POST "${SERVICE_URL}/experimental/skill-predictions" \
  -H "Content-Type: application/json" \
  -d '{
    "observed_present": ["python", "pytorch"],
    "observed_absent": ["tableau", "excel"],
    "unknown": ["deep learning", "tensorflow", "llm", "sql", "spark", "aws"],
    "method": "cooccurrence",
    "top_k": 5
  }' | python3 -m json.tool
```

Interactive OpenAPI documentation is also live at `https://careergraph-skill-api-qqadfvuesq-uc.a.run.app/docs`.

---

## 7. Inspecting Google Cloud Logging

Every request to `/experimental/skill-predictions` and `/experimental/skill-predictions/model` emits a single-line structured JSON log ingested automatically by Cloud Run into **Google Cloud Logging** with `jsonPayload.component = "careergraph-skill-factor-api"`, `model_version`, `method`, `http_status`, `duration_ms`, and ternary skill counts (`observed_present_count`, `observed_absent_count`, `unknown_evaluated_count`).

### Option A: Query via Repository Helper Script (ADC)

```bash
uv run --no-sync --project src/skill-factor python cloud/api_service/deploy_cloud_run.py logs \
  --project ap-215 \
  --service careergraph-skill-api \
  --limit 10
```

### Option B: Query via `gcloud logging read`

```bash
gcloud logging read \
  'resource.type="cloud_run_revision" AND resource.labels.service_name="careergraph-skill-api" AND jsonPayload.component="careergraph-skill-factor-api"' \
  --project=ap-215 \
  --limit=10 \
  --format="json(timestamp, severity, jsonPayload)"
```

### Option C: Google Cloud Console (Logs Explorer)

1. Open **Google Cloud Console -> Logging -> Logs Explorer** in project `ap-215`.
2. Paste the filter:
   ```text
   resource.type="cloud_run_revision"
   resource.labels.service_name="careergraph-skill-api"
   jsonPayload.component="careergraph-skill-factor-api"
   ```
3. Expand `jsonPayload` on any entry to inspect `message` (`skill_prediction_completed`, `skill_prediction_rejected`, or `skill_model_metadata_served`), `model_version`, `method`, and `duration_ms`.

---

## 8. Known Limits

1. **Recorded source commit.** The runs above record `source_commit=2a6a5163aaa32d0a6e6870081c5a70ed5eefc053`,
   the branch head when the images were built. The skill-factor code was not committed at that time, so that
   commit does not contain it. Until a rerun from a committed tree, the image digests identify the exact code.
2. **Separate project.** This workflow runs in project `ap-215`. The line-classifier workflow runs in
   `ms3-run-513900`. The two do not share storage, images, or service accounts.
3. **Not connected to ranking.** Skill prediction is an experimental endpoint. Nothing here shows that it
   improves résumé matching.
4. **Cloud runs predate this code.** The Vertex job, the pipeline run, the deployed service and the screenshots
   come from November 12, when the code also fitted two factor models. Those models were removed because they
   did not beat co-occurrence counting. `data/models/skill_factor_bundle.json` is the model file from that run
   with the two factor models taken out; the counting model in it is unchanged. The deployed service still serves
   the earlier file, so its default method differs until it is redeployed. A rerun from this branch is needed
   for the evidence to match the code exactly.
