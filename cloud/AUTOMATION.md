# Daily Tracker export to Vertex preprocessing

The Tracker workflow uploads its afternoon snapshot to
`gs://ms3_data_ingestion/careergraph/exports/`. The companion draft PR in
`jasperrrliu-ui/job-search` starts `careergraph-job-launcher` only after that
upload step succeeds. The launcher reads `exports/latest.json`, validates the
manifest, and submits the preprocessing-only Vertex spec. It does not run the
full parser or publish a search release.

## One-time deployment

Run these commands in Cloud Shell for project `ms3-run-513900` after the
CareerGraph preprocessing CI has published the launcher fix. Set `IMAGE` to
the exact image shown in that successful CI run, and `EXPORTER` to the value of
the `GCP_TRACKER_EXPORT_SA` variable in the `job-search` repository. Review
the account names before applying the IAM bindings.

```bash
PROJECT=ms3-run-513900
REGION=us-central1
IMAGE=us-central1-docker.pkg.dev/ms3-run-513900/ms3/job-pipeline:REPLACE_WITH_PUBLISHED_COMMIT_SHA
EXPORTER=REPLACE_WITH_GCP_TRACKER_EXPORT_SA
LAUNCHER=ingestion-pipeline-launcher@ms3-run-513900.iam.gserviceaccount.com
RUNTIME=ingestion-pipeline@ms3-run-513900.iam.gserviceaccount.com

gcloud run jobs deploy careergraph-job-launcher \
  --project="$PROJECT" --region="$REGION" --image="$IMAGE" \
  --service-account="$LAUNCHER" --max-retries=0 \
  --args="--store,gs://ms3_data_ingestion/careergraph,launch,--project,$PROJECT,--region,$REGION,--mode,preprocess,--template,gs://ms3_data_ingestion/careergraph/specs/preprocess_pipeline.yaml,--pipeline-root,gs://ms3_data_ingestion/vertex-pipelines,--service-account,$RUNTIME"

gcloud storage buckets add-iam-policy-binding gs://ms3_data_ingestion \
  --member="serviceAccount:$LAUNCHER" --role="roles/storage.objectUser"
gcloud projects add-iam-policy-binding "$PROJECT" \
  --member="serviceAccount:$LAUNCHER" --role="roles/aiplatform.user"
gcloud iam service-accounts add-iam-policy-binding "$RUNTIME" \
  --project="$PROJECT" --member="serviceAccount:$LAUNCHER" \
  --role="roles/iam.serviceAccountUser"
gcloud run jobs add-iam-policy-binding careergraph-job-launcher \
  --project="$PROJECT" --region="$REGION" \
  --member="serviceAccount:$EXPORTER" --role="roles/run.jobsExecutor"
```

The GitHub step does not use execution overrides, so the exporter only needs
the job execution role. Merge the `job-search` PR after this deployment.

## First scheduled verification

On the next afternoon Tracker run, check that `Upload CareerGraph snapshot`
and `Start CareerGraph preprocessing` succeeded. The Cloud Run Job confirms
submission, not completion of all Vertex tasks. In Vertex AI Pipelines, check
the six preprocessing tasks. Then open
`careergraph/runs/run_tracker-YYYY-MM-DD/summary.json` in GCS and confirm
`tracker_run_id` equals that afternoon's `exports/latest.json` run ID.
The same Tracker export must not create a second Vertex job when the GitHub
workflow is rerun. A separate alert or daily status report should monitor
Vertex completion and queue counts after submission.
