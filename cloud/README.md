# Cloud: daily job pipeline

```
Cloud Scheduler (daily) -> Cloud Run job careergraph-daily-launcher -> Vertex pipeline careergraph-daily
    collect -> state -> parse -> publish-parsed
                         \-> Cloud Run service line-classifier-v5 (private)  +  gpt-oss-120b on Vertex MaaS
```

What each step does, its rules and quality levels: [src/job-pipeline/DAILY.md](../src/job-pipeline/DAILY.md).
Parsing: [src/job-pipeline/PARSING.md](../src/job-pipeline/PARSING.md), [src/jd-parser/README.md](../src/jd-parser/README.md).

| File | What it is |
|---|---|
| `job_pipeline.py` | The Vertex pipeline (4 container steps of the job-pipeline image) |
| `cloudbuild.job_pipeline.yaml` | Build the job-pipeline image, compile the pipeline, upload the spec |
| `line_classifier_serve/` | The v5 classifier service (server, Dockerfile, Cloud Build) |
| `line_classifier_pipeline.py`, `line_classifier_train/` | ML workflow: train the classifier on a T4, MLflow tracking, gate, registry, deploy ([README](line_classifier_train/README.md)) |
| `../scripts/setup.sh` | Creates everything in one project from `.env` |

## Deploy into a project

All settings are in `.env`; only `PROJECT_ID` must be set. Nothing in the code names a project,
so moving to another project is a new `.env` plus `setup.sh`.

1. **Upload the classifier checkpoints once** (they are in Drive, so from Colab):

   ```python
   from google.colab import auth, drive
   drive.mount('/content/drive'); auth.authenticate_user(project_id='YOUR_PROJECT_ID')
   !gcloud storage buckets create gs://YOUR_PROJECT_ID-careergraph --location us-central1 --uniform-bucket-level-access || true
   !gcloud storage cp "/content/drive/MyDrive/CareerGraph Practice/retrain/model3label_v5_s"*.pt \
       gs://YOUR_PROJECT_ID-careergraph/careergraph-v6/ml/line-classifier/v5/
   ```

2. **Enable `gpt-oss-120b`** in Vertex AI Model Garden for the project (one click; `setup.sh` checks it).

3. **In Cloud Shell**, from the repository root:

   ```bash
   cp .env.example .env && nano .env        # set PROJECT_ID
   bash scripts/setup.sh                    # ~15 min: APIs, bucket, accounts, 2 image builds, services, schedule
   bash scripts/setup.sh run                # start the first run now
   ```

   `setup.sh` is safe to re-run. After code changes: `bash scripts/setup.sh pipeline`
   (job pipeline) or `bash scripts/setup.sh classifier` (classifier).

4. **Check the run** in Vertex AI > Pipelines. The first run parses every job (~650, about
   2 hours at 8 in parallel); later runs parse only new or changed JDs. When it finishes:

   ```bash
   gcloud storage cat gs://$BUCKET/careergraph-v6/runs/run_$(date -u +%F)/report.json
   ```

## Retrain and deploy the classifier (ML workflow)

Automatic: a merge to main that changes the training data or training code runs
`.github/workflows/retrain.yml` (set up once with `bash scripts/setup.sh github-trigger OWNER/REPO`).
By hand:

```bash
bash scripts/setup.sh train-image      # ~10 min, after training-code changes
bash scripts/setup.sh train            # ~55 min: prepare -> baseline -> train (T4) -> evaluate (gate) -> register -> deploy
bash scripts/setup.sh mlflow-ui        # Web Preview, port 8080
bash scripts/setup.sh promote 1        # serve any registered version (e.g. roll back)
```

The classifier image holds code only; each Cloud Run revision reads its checkpoints from `MODEL_URI`
at start-up, so deploying a model is a new revision and rolling back is a traffic switch.
Details: [line_classifier_train/README.md](line_classifier_train/README.md).

## Accounts (least privilege)

| Account | Can |
|---|---|
| `careergraph-pipeline` (runs the 4 steps) | read/write the bucket, call Vertex (LLM, embeddings), invoke the classifier, write logs |
| `careergraph-launcher` | read/write the bucket, submit Vertex runs as `careergraph-pipeline` |
| `careergraph-scheduler` | start the launcher job |
| `careergraph-classifier` | nothing (the service needs no Google APIs) |

## A red day

A red state step keeps the ledger on the last good run and stops the pipeline; the app keeps
yesterday's release. Look at `runs/<run_id>/summary.json` (`quality.checks`) and the report line. To accept it:

```bash
bash scripts/setup.sh accept run_YYYY-MM-DD
```

That submits attempt 2 of the same run: collect is reused (no re-polling), state accepts and
moves the ledger, then parse and publish run.

## Costs

Classifier: Cloud Run, scales to zero. Pipeline: one Vertex run a day (small CPU containers).
LLM: about 2 calls per new JD (a few dozen a day after the first run).
