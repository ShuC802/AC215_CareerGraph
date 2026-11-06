# CareerGraph MS3: preprocessing before JD parsing

## What exists now

The Tracker's manual export to `gs://ms3_data_ingestion/careergraph/exports/` has
been tested separately. It writes **all** active-company job rows, including
OPEN and CLOSED rows, plus a manifest and `exports/latest.json`. The export is
source data; Tracker's personal ranking is not imported into CareerGraph.

This branch implements an independent `preprocess` Vertex AI Pipeline:

```text
Tracker export in GCS
  -> validate-export (compressed SHA-256, row count, source health)
  -> ingest-diff (stable IDs, exact JD hash, previous prepared snapshot)
  -> screen-titles (four role families, explicit senior titles)
  -> check-jds (missing or suspiciously short source text)
  -> preprocess-finalize (queues, accounting, prepared/current.json)
```

This mode does **not** run JD requirement parsing, a hosted model, audit,
embeddings, publishing, or the resume service. The separate `full` pipeline
definition remains available for later work; it has not been made dependent on
the preprocessing queue yet. Do not submit `full` to test this stage.

The current Tracker GitHub workflow exports only when manually dispatched with
`upload_to_gcs=true`. A daily GCS export and CareerGraph scheduler are **not**
deployed by this code change. GCS stores objects; Vertex containers produce the
screening and queue objects. There is currently no consumer for the refetch
request queue.

## Output contract

All paths below are under `gs://ms3_data_ingestion/careergraph/`:

| Object | Contents |
| --- | --- |
| `runs/<run_id>/export_validation.json` | Source checksum, row and company counts |
| `runs/<run_id>/snapshot.jsonl` | CareerGraph job records with exact source JD text and hash |
| `runs/<run_id>/diff.jsonl` | One action per stable job ID: new, reopened, closed, changed, unchanged |
| `runs/<run_id>/title_screening.jsonl` | Title-only scope decision for each snapshot row |
| `runs/<run_id>/screening.jsonl` | One final screening decision and reason per snapshot row |
| `runs/<run_id>/parse_queue.jsonl` | Full source JD records for target, OPEN, verified jobs with usable text |
| `runs/<run_id>/refetch_requests.jsonl` | Target job IDs and ATS locator data for missing/suspicious text |
| `runs/<run_id>/summary.json` | Counts, artifact locations and checksums |
| `prepared/current.json` | Pointer to the last successfully prepared snapshot; used by the next diff |

`refetch_requests.jsonl` is a request list, not a repaired JD. The Tracker must
later read it and make targeted ATS detail requests, then export a new immutable
snapshot. The current Workday poll already retries short historical descriptions;
other ATS providers still need targeted refetch logic. An empty or short JD is
flagged without claiming its original ATS page is complete or incomplete with
certainty. A JD shorter than 100 non-whitespace characters is flagged as
`suspect_short`; this threshold is configurable in `preprocessing.py`.

Preprocessing does not interpret degree and years-of-experience alternatives.
A title such as `Data Scientist` enters the parse queue even if its JD mentions
three years: the existing JD parser and matcher handle OR qualification paths.
Mixed-level titles such as `Data Scientist (II-Senior)` are retained rather than
hard-excluded. The title rules keep all 239 verified October baseline titles.
The queue includes all currently parse-ready jobs; the later parser cache decides
which unchanged JDs need another parse.

The first successful preprocess run advances `prepared/current.json`. The next
run compares against that pointer, independently of `live/current.json`, so a
preprocess-only trial can produce a real day-two diff without publishing a job
search release. A failed company poll carries its previous jobs forward with
`source_verified=false`; those jobs are not closed or sent to the parser.

## Local verification

The focused tests use two generated Tracker exports, one changed JD, one repaired
JD, one removed job, explicit senior and irrelevant titles, a failed company
poll, and a checksum failure. They do not call any model or GCP API:

```powershell
python -m unittest discover -s src/job-pipeline/tests -p test_preprocessing.py -v
```

Use an existing Python environment with `kfp` to compile and inspect the Vertex
graph. The image URI must point to the **built image that contains this branch**:

```powershell
$env:JOB_PIPELINE_IMAGE = 'us-central1-docker.pkg.dev/ms3-run-513900/ARTIFACT_REPO/job-pipeline:VERSION'
python cloud/job_pipeline.py --mode preprocess --output preprocess_pipeline.yaml
```

The compiled graph has five tasks: `validate-export`, `ingest-diff`,
`screen-titles`, `check-jds`, `finalize-preprocessing`. It has no parser or
embedding task.

## First GCP run

1. From a terminal in the CareerGraph repository, build and push the image.
   Replace `ARTIFACT_REPO` with the Docker repository you created in Artifact
   Registry. This uploads the local source directly to Cloud Build; it does not
   connect GitHub to Cloud Build:

   ```powershell
   $image = 'us-central1-docker.pkg.dev/ms3-run-513900/ARTIFACT_REPO/job-pipeline:preprocess-1'
   gcloud builds submit . --project ms3-run-513900 `
     --config cloud/cloudbuild.preprocess.yaml --substitutions "_IMAGE=$image"
   ```

   The invoking identity must be able to submit builds and the build service
   identity must be able to push to this Artifact Registry repository.

2. Compile `cloud/job_pipeline.py --mode preprocess` with **that same** image
   URI and upload the spec:

   ```powershell
   $env:JOB_PIPELINE_IMAGE = $image
   uv run --project src/job-pipeline --extra compile python cloud/job_pipeline.py `
     --mode preprocess --output preprocess_pipeline.yaml
   gcloud storage cp preprocess_pipeline.yaml `
     gs://ms3_data_ingestion/careergraph/specs/preprocess_pipeline.yaml
   ```

3. Submit a Vertex AI Pipeline run in `ms3-run-513900`, region `us-central1`,
   with `pipeline_root=gs://ms3_data_ingestion/vertex-pipelines`, runtime service
   account `ingestion-pipeline@ms3-run-513900.iam.gserviceaccount.com`, template
   `gs://ms3_data_ingestion/careergraph/specs/preprocess_pipeline.yaml`, and:

   ```text
   store          = gs://ms3_data_ingestion/careergraph
   tracker_run_id = tracker-manual-42166462613-1
   run_id         = preprocess_tracker_manual_42166462613_1
   ```

4. In Vertex AI Pipelines, inspect all five task statuses. In GCS, open
   `careergraph/runs/preprocess_tracker_manual_42166462613_1/summary.json`.
   Confirm `export_job_count`, `export_status_counts`,
   `export_empty_description_count`, `prepared_job_count`, `change_counts`,
   `decision_counts`, queue lengths,
   and that `prepared/current.json` points to this run. The first run is a
   baseline: its jobs will mainly be `new`.
5. After the next Tracker export exists, submit a **new** `run_id` pinned to that
   Tracker export. Compare its `summary.json` with the first run. Unchanged jobs
   should appear as `unchanged` rather than `new`.

The existing Cloud Run launcher can submit this same `preprocess` spec after
the manual run is verified. Its mode defaults to `preprocess`; it only checks
source freshness and submits Vertex, leaving ingest and diff visible in Vertex.
The launcher uses `ingestion-pipeline-launcher@ms3-run-513900.iam.gserviceaccount.com`;
it needs permission to submit Vertex jobs as the pipeline service account and
to read the export manifest. Only after manual runs succeed should
`cloud/nightly_workflow.yaml` and Cloud Scheduler be configured.

The October 239-job MS2 dataset remains a separate local baseline. Running this
preprocess path does not overwrite it or create a published search release.
