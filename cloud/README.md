# MS3 serverless data flow

The 239-job October dataset remains the local Compose baseline. Cloud mode uses
versioned releases in GCS. The two triggers do not share a process:

```text
Tracker GitHub Actions poll -> SQLite -> compressed full export + manifest in GCS
Cloud Scheduler -> Workflows -> Cloud Run launcher job -> ingest/diff in GCS
  -> Vertex AI Pipeline: JD parse -> coverage audit -> job embedding -> publish
  -> GCS live/current.json (atomic generation check)

Browser -> public Cloud Run FastAPI -> GCS resume run + Cloud Tasks
  -> private Cloud Run worker -> resume extraction -> retrieval -> matching
  -> recommendation -> GCS result -> public FastAPI polling
```

## Data contract and gates

The Tracker export is a complete row set, including OPEN and CLOSED jobs, plus
per-company poll success. `manifest.json` records the compressed file SHA-256,
row count, export time, and source run ID. Upload the compressed file, then its
manifest, then `exports/latest.json` **last**. CareerGraph checks all three
before ingest. A failed company poll carries its previously published jobs
forward with `source_verified=false`; it cannot close those jobs.

CareerGraph preserves `description` verbatim. Its `content_hash` is SHA-256 of
that exact JD text, separate from metadata and separate from the Tracker's
whole-row hash. A new or changed JD gets parsed. Unchanged JD parse and
embedding artifacts are reused by versioned cache key. Closed jobs stay in
the snapshot and diff, but leave the published search index.

Every OPEN job receives a parse, audit, and index status. Common statuses are
`missing_jd`, `parse_failed`, `audit_uncertain`, `role_level_unknown`, and
`indexed`. The release manifest counts all OPEN statuses; only `indexed` jobs
appear in retrieval. The audit checks source-line accounting and gives ignored
clauses a separate LLM review. This detects some omissions automatically; it
cannot prove that every semantic requirement was extracted. Uncertain jobs
remain visible in `status.jsonl` and out of recommendations.

The release contains `jobs.json`, `jd_requirements.jsonl`,
`job_embeddings.jsonl`, `status.jsonl`, and `manifest.json` under one immutable
`releases/<run_id>/` prefix. The API pins one release ID when a resume request
is queued. It verifies artifact checksums on load. A concurrent newer release
does not change an in-flight request.

## Deploy inputs

Set these values in your deployment environment; they are project-specific:

| Value | Use |
| --- | --- |
| `PROJECT_ID`, `REGION` | GCP project and region for Cloud Run, Vertex AI, Scheduler, Workflows, Tasks |
| `DATA_STORE=gs://BUCKET/careergraph` | Tracker exports, versioned releases, and resume runs |
| `PIPELINE_ROOT=gs://BUCKET/vertex-pipelines` | Vertex AI Pipeline artifacts |
| `JOB_PIPELINE_IMAGE`, `API_IMAGE` | Artifact Registry image URIs |
| `PARSER_MODEL` | Hosted parser model used by the existing JD parser |
| `OPENAI_BASE_URL` | `https://aiplatform.googleapis.com/v1/projects/PROJECT_ID/locations/global/endpoints/openapi` for Vertex MaaS parser/auditor calls |
| `PIPELINE_SA`, `LAUNCHER_SA`, `API_SA`, `WORKER_SA`, `TASK_INVOKER_SA` | Separate service accounts |
| `TRACKER_WIF_PROVIDER`, `TRACKER_EXPORT_SA` | GitHub Actions federation for Tracker export |

Enable Cloud Run, Cloud Build or Artifact Registry, GCS, Vertex AI, Cloud Tasks,
Workflows, Cloud Scheduler, and IAM Credentials APIs. The Tracker export account
can create `exports/*` objects and update `exports/latest.json`. The launcher
can read exports, write `runs/*`, and submit Vertex Pipeline jobs using
`PIPELINE_SA`. The pipeline account can read/write pipeline objects, call the
parser model and Vertex embeddings, and update `live/current.json`. The API
reads `live/*` and `releases/*`, writes `resume-runs/*`, and enqueues Tasks.
The task invoker has `run.invoker` on the private worker. Grant each account
access to its exact resources and verify the IAM bindings before scheduling.

Set `OPENAI_BASE_URL` on the API service to the Vertex MaaS URL above, and set
`GCP_PROJECT_ID`, `OPENAI_MODEL`, and `RESUME_MODEL`. These are needed for the
existing resume parser/matcher. The JD parse and audit tasks in the Vertex
Pipeline set `OPENAI_BASE_URL` on each KFP task explicitly; Cloud Run Job
environment variables are not inherited by Vertex Pipeline task containers.
The launcher identity also needs permission to submit Vertex jobs as
`PIPELINE_SA` (`iam.serviceAccounts.actAs` / Service Account User on that
account). `PIPELINE_SA` needs Vertex AI user permissions and GCS access to the
data and pipeline buckets.

Build from the repository root:

```sh
docker build -f src/job-pipeline/Dockerfile -t "$JOB_PIPELINE_IMAGE" .
docker build -f src/api-service/Dockerfile -t "$API_IMAGE" .
docker push "$JOB_PIPELINE_IMAGE"
docker push "$API_IMAGE"
JOB_PIPELINE_IMAGE="$JOB_PIPELINE_IMAGE" uv run --project src/job-pipeline --extra compile python cloud/job_pipeline.py --output job_pipeline.json
gcloud storage cp job_pipeline.json "$DATA_STORE/specs/job_pipeline.json"
```

Create a Cloud Run **Job** named `careergraph-job-launcher` from the pipeline
image, with entrypoint `python -m careergraph_jobs` and arguments equivalent to:

```text
--store DATA_STORE launch --project PROJECT_ID --region REGION --model PARSER_MODEL
--template DATA_STORE/specs/job_pipeline.json --pipeline-root PIPELINE_ROOT
--service-account PIPELINE_SA
```

Deploy `cloud/nightly_workflow.yaml` as a Workflow with permission to execute
that job. Schedule it with Cloud Scheduler using an authenticated Workflow
execution target in the desired timezone. The suggested nightly time is a
configuration choice, not a code assumption. The launcher refuses an export
older than 36 hours or one with no successful company polls.

Deploy the API image as two Cloud Run services. The public service uses its
default `app:app` command. The private worker overrides the command to
`uvicorn worker:app --app-dir src/api-service --host 0.0.0.0 --port 8000`.
Set `CAREERGRAPH_DATA_STORE=DATA_STORE` and
`CAREERGRAPH_RUN_STORE=DATA_STORE` on both. On the public service, also set
`CAREERGRAPH_WORKER_URL`, `CAREERGRAPH_TASKS_QUEUE` (full queue resource name),
and `CAREERGRAPH_TASKS_SA`. Set Cloud Tasks dispatch and Cloud Run worker
timeouts long enough for the existing matching process, up to the supported
Cloud Tasks HTTP deadline, and keep worker concurrency low while evaluating
latency. Keep the private service behind IAM; the task uses an OIDC token.

For the first cloud test, deploy only the Tracker export, bucket, launcher job,
Vertex pipeline, and a manual Workflows execution. Do not create the Scheduler
until one manual run has produced a release and its manifest/status counts have
been checked. Test the separate resume trigger after the job release is live:
deploy API and private worker, create the Cloud Tasks queue, and submit one
sample resume. The October 239-job baseline remains available through local
Compose; set `CAREERGRAPH_RELEASE_ID` only when deliberately testing a pinned
Cloud release.

## Local two-run proof

```sh
uv run --project src/api-service --group dev python -m pytest -q src/api-service/tests src/job-pipeline/tests
```

`test_two_runs_reuse_unchanged_jd_and_vectors` starts from a full export, then
changes one JD. It verifies one JD change, two jobs still indexed, and exactly
one new embedding call. The other tests cover an empty JD, a failed company
poll, the Tracker export contract, and API release pinning. These use fake
embedding calls; a deployed smoke run still needs live GCP credentials and
model access. The manifest and status counts from two consecutive live runs
are the production evidence for the initial load and the next-day delta.
