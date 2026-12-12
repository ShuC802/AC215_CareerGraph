# CareerGraph MS3: preprocessing before JD parsing

> **MS4 note.** This file describes the MS3 preprocessing stage only. The
> `preprocess-parse` pipeline in `cloud/job_pipeline.py` also parses requirements
> and publishes the job release that the app reads: see
> [PARSING.md](../src/job-pipeline/PARSING.md) and section 2 of [docs/DESIGN.md](../docs/DESIGN.md#2-solution-architecture).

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
  -> refresh-source-jds (official ATS fields for target openings, with seven-day cache)
  -> check-jds (source-retrieved text or unresolved status)
  -> preprocess-finalize (queues, accounting, prepared/current.json)
```

This mode does **not** run JD requirement parsing, a hosted model, audit,
embeddings, publishing, or the resume service. The separate `full` pipeline
definition remains available for later work; it has not been made dependent on
the preprocessing queue yet. Do not submit `full` to test this stage.

The Tracker's current GitHub workflow contains an afternoon GCS export path;
the manual export has been observed in GCS, but scheduled export success has
not been verified here. A CareerGraph scheduler is **not** deployed by this
code change. GCS stores objects; Vertex containers produce the screening and
queue objects. The five supported ATS sources are refreshed directly by the
preprocessing step; unresolved providers and request failures remain in a
separate queue.

## Output contract

All paths below are under `gs://ms3_data_ingestion/careergraph/`:

| Object | Contents |
| --- | --- |
| `runs/<run_id>/export_validation.json` | Source checksum, row and company counts |
| `runs/<run_id>/snapshot.jsonl` | CareerGraph job records with exact source JD text and hash |
| `runs/<run_id>/diff.jsonl` | One action per stable job ID: new, reopened, closed, changed, unchanged |
| `runs/<run_id>/title_screening.jsonl` | Title-only scope decision for each snapshot row |
| `runs/<run_id>/source_registry.json` | Pinned Tracker company-to-ATS token registry for this run |
| `runs/<run_id>/source_checked_jds.jsonl` | Official ATS fields for current targets and previously live jobs being checked for closure |
| `runs/<run_id>/source_unresolved.jsonl` | Target jobs whose official JD fields could not be collected |
| `runs/<run_id>/source_enrichment.json` | Fetch, reuse and unresolved counts by reason |
| `runs/<run_id>/screening.jsonl` | One final screening decision and reason per snapshot row |
| `runs/<run_id>/parse_queue.jsonl` | Active/suspect target jobs with usable official text, including retained jobs missing from today's snapshot |
| `runs/<run_id>/refetch_requests.jsonl` | Target job IDs and ATS locator data still needing source repair |
| `runs/<run_id>/summary.json` | Counts, artifact locations and checksums |
| `prepared/current.json` | Pointer to the last successfully prepared snapshot; used by the next diff |
| `runs/<run_id>/job_ledger.jsonl` | Lifecycle state of every tracked target job (see below) |
| `runs/<run_id>/previous_prepared.json` | The prepared run this run was compared against, pinned for retries |

### Job lifecycle and the quality gate

A failed fetch is never evidence that a job closed. `preprocess-finalize` combines two
sources per target job: Tracker status (only when that company's poll succeeded) and
CareerGraph's own official-ATS check. The official posting being live keeps a job active,
even if Tracker says closed (recorded as a conflict). Both sources saying closed closes it
at once; one source closes it only after two consecutive runs (`suspect_closed` in between),
and not when one company loses most of its jobs in a single run (`mass_closure_held`). With
no usable evidence the status is unchanged; after 7 days without confirmation the job becomes
`stale` (not closed; it recovers when evidence returns). Live jobs are parsed from fresh
official text or, while it is at most 7 days old, the last good text (`carried_forward`).
An unknown result interrupts consecutive closure confirmations: closed, unknown, closed
leaves a job suspect with one confirmation. The ledger retains the complete last-known job
alongside its last good official text. Existing runs without a ledger are initialized by
joining their snapshot and source-checked text on `job_id`.
Queue admission always applies the existing title rules to the latest known title.
An excluded role or senior title stays in the ledger with `title_scope` recorded and
`queue=hold`; its historical JD cannot override that exclusion. If its title becomes
eligible again, its retained JD can be reused within the existing age limit.

Source checks also include previously active/suspect jobs that Tracker now marks closed or
omits. Those checks bypass the text cache and use the current official response. Source
collection and finalization share the prepared baseline pinned before source checks, so a
retry uses the same candidates even after the prepared pointer advances.

Each run's `summary.json` has `lifecycle` counts and a `quality` report compared with the
previous prepared run. A degraded run (parse queue below half of the last run, a jump in
failed company polls, or a closure spike) writes its artifacts but does **not** advance
`prepared/current.json`, and the task fails so the Vertex run shows red. After review, rerun
`preprocess-finalize` with `CAREERGRAPH_ACCEPT_DEGRADED=<run_id>` to accept it. Queue-drop
checks use the actual `parse_queue.jsonl` row count. `decision_counts` describes snapshot
screening; use `lifecycle.parse_queue_count` for the final queue, which can include retained
jobs absent from that snapshot. Historical queue and failed-poll counts from November 6–27
do not trigger the corresponding two checks; the available artifacts do not support a full
historical lifecycle or closure-spike replay.

`refresh-source-jds` uses the same field-joining approach tested locally on the
Tracker export: Greenhouse `content`, Ashby description HTML/plain, Lever
`descriptionPlain + lists + additionalPlain + salaryDescriptionPlain`, and
SmartRecruiters job-ad sections, and the Workday CXS detail endpoint
(`timeType` + `jobDescription`, one request per listing path). Workday text is
fetched here rather than taken from the Tracker export because the Tracker
flattens each JD onto one line, which the line classifier cannot use. It accepts
text only when it has at least 300 non-whitespace characters and 50 words. This is
**source-field collection**, not proof that every company page is complete.
Oracle HCM, iCIMS, HTML-only and other unsupported ATS jobs remain unresolved and
do not enter the parser queue.
`refetch_requests.jsonl` records those cases, not repaired JDs.

Current target OPEN jobs and previously live jobs needing closure confirmation are refreshed.
On the manual 36,362-row export, the
current four-family title rules find 427 OPEN candidates before source-health
checks. The separate local 3,802-row training pool uses a deliberately wider
data-related title filter and includes no classifier labels. It is not a parser
queue. Unchanged source-checked text is reused for up to seven days; new,
changed and previously unresolved jobs are retried. This limits daily ATS
requests while periodically detecting changes in fields omitted by Tracker's
original description hash.

Preprocessing does not interpret degree and years-of-experience alternatives.
A title such as `Data Scientist` enters the parse queue even if its JD mentions
three years: the existing JD parser and matcher handle OR qualification paths.
Mixed-level titles such as `Data Scientist (II-Senior)` are retained rather than
hard-excluded. The title rules keep all 239 verified October baseline titles.
The queue includes active/suspect target jobs with current or recent retained official text;
the later parser cache decides which unchanged JDs need another parse.

The first successful preprocess run advances `prepared/current.json`. The next
run compares against that pointer, independently of `live/current.json`, so a
preprocess-only trial can produce a real day-two diff without publishing a job
search release. A failed company poll carries its previous jobs forward with
`source_verified=false`; those jobs are not closed or sent to the parser.
An export with no successful company polls is rejected before a new snapshot.

## Observed Vertex preprocessing run

On November 12, 2026, the `careergraph-preprocess` pipeline run
`careergraph-preprocess-run-tracker-2026-11-12-b135fcc5c3d7` completed all
six steps in `us-central1` (15 minutes 37 seconds). Its displayed parameters
were `run_id=run_tracker-2026-11-12`,
`tracker_run_id=tracker-2026-11-12`, and
`store=gs://ms3_data_ingestion/careergraph`. The runtime service account was
`ingestion-pipeline@ms3-run-513900.iam.gserviceaccount.com`.
The [Vertex run screenshot](../deliverables/vertex-preprocess-success.png)
shows the six green components and run summary. It confirms workflow
completion; it does not by itself validate the contents of the resulting
`summary.json` or `parse_queue.jsonl` objects.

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

The compiled graph has six tasks: `validate-export`, `ingest-diff`,
`screen-titles`, `refresh-source-jds`, `check-jds`, `finalize-preprocessing`.
It has no parser or embedding task.

## Automatic image and spec publishing from GitHub

The dedicated `.github/workflows/preprocess.yml` workflow runs on merges to
`main` (pull requests into `main` only validate). It ran on `ms4-jasper` during MS4. It tests preprocessing and Workday source enrichment, compiles and inspects the six-task Vertex
graph, and builds the job-pipeline Docker image. The spec and image both refer
to the full commit SHA. After these checks, GitHub Actions authenticates to
GCP, pushes the image to Artifact Registry, and uploads both
`careergraph/specs/preprocess_pipeline-<SHA>.yaml` and the current spec
`careergraph/specs/preprocess_pipeline.yaml`. If pushing the image fails, the
spec is not updated. The older `.github/workflows/ci.yml` continues to check
the demo app on every push and pull request; its full-pipeline tests are not a gate
for this branch. This workflow does **not** run Vertex, parse JDs, schedule
Tracker, or publish a search release. No Cloud Build GitHub connection or JSON
service-account key is needed. `cloud/cloudbuild.preprocess.yaml` remains only
as a manual fallback.

### One-time GCP setup

Run the following **once** in this project's Cloud Shell. These are resource
IDs, not secrets. The repo is `ShuC802/AC215_CareerGraph`, even though Jasper
is a collaborator. The provider accepts tokens only from that repository's
`main` branch (`ms4-jasper` during MS4; `scripts/setup_ml_retraining_gcp.sh`
moves the condition). The publisher service account is separate from the
Tracker exporter, Vertex runtime, and Cloud Build's default compute account.

```bash
PROJECT=ms3-run-513900
NUMBER=553070656067
PUBLISHER=careergraph-image-publisher@${PROJECT}.iam.gserviceaccount.com

gcloud services enable iam.googleapis.com iamcredentials.googleapis.com \
  sts.googleapis.com artifactregistry.googleapis.com --project="$PROJECT"

gcloud iam workload-identity-pools create careergraph-github \
  --project="$PROJECT" --location=global --display-name="CareerGraph GitHub"

gcloud iam workload-identity-pools providers create-oidc careergraph-branch \
  --project="$PROJECT" --location=global \
  --workload-identity-pool=careergraph-github \
  --issuer-uri="https://token.actions.githubusercontent.com" \
  --attribute-mapping="google.subject=assertion.sub,attribute.repository=assertion.repository" \
  --attribute-condition="assertion.repository == 'ShuC802/AC215_CareerGraph' && assertion.ref == 'refs/heads/ms4-jasper'"

gcloud iam service-accounts create careergraph-image-publisher \
  --project="$PROJECT" --display-name="CareerGraph image and spec publisher"

gcloud iam service-accounts add-iam-policy-binding "$PUBLISHER" \
  --project="$PROJECT" --role="roles/iam.workloadIdentityUser" \
  --member="principalSet://iam.googleapis.com/projects/$NUMBER/locations/global/workloadIdentityPools/careergraph-github/attribute.repository/ShuC802/AC215_CareerGraph"

gcloud artifacts repositories add-iam-policy-binding ms3 \
  --project="$PROJECT" --location=us-central1 \
  --member="serviceAccount:$PUBLISHER" --role="roles/artifactregistry.writer"

gcloud storage buckets add-iam-policy-binding gs://ms3_data_ingestion \
  --member="serviceAccount:$PUBLISHER" --role="roles/storage.objectUser"
```

The Artifact Registry role is scoped to the existing `ms3` repository. The GCS
role is on the existing bucket because the job updates the `current` spec; it
does not grant permissions on other buckets. The publisher cannot start Vertex
pipeline runs. Do not add the publisher's permissions to
`ingestion-pipeline@...` or the old Cloud Build default compute account.

For an existing MS3 provider, migrate its branch condition before pushing the
MS4 workflow (the command updates only the existing provider's condition):

```bash
gcloud iam workload-identity-pools providers update-oidc careergraph-branch \
  --project="$PROJECT" --location=global \
  --workload-identity-pool=careergraph-github \
  --attribute-condition="assertion.repository == 'ShuC802/AC215_CareerGraph' && assertion.ref == 'refs/heads/ms4-jasper'"
```

The repository restriction and the publisher's existing roles stay the same;
the old MS3 ref no longer passes this provider's condition. Both push and manual
workflow runs can publish only from `ms4-jasper`; pull requests only validate.
Publishing the image and specs does not execute Vertex or update the launcher
service's image. The current Vertex spec points its six tasks at the new image;
the next submitted preprocessing run uses that spec.

After IAM propagation, push this workflow to `ms4-jasper`. If the first run
failed because IAM was not ready, use GitHub Actions → Preprocessing CI and
publish → that run → Re-run all jobs. Check that
`Validate preprocessing and publish image` succeeds and that its `Push image to
Artifact Registry` and `Upload immutable and current Vertex specs` steps both
completed. Then in
GCP verify the image tag under Artifact Registry → `ms3` → `job-pipeline` and
both spec objects under GCS → `ms3_data_ingestion` → `careergraph/specs`.
Each SHA spec is an exact record of which image Vertex would run; the current
spec points to the most recently successful publish. A code push does not
automatically submit a Vertex run.

## Automatic retraining of the line classifier (MS5)

`.github/workflows/ml.yml` retrains the requirement-line classifier whenever a
merge to `main` changes its training code or its labelled lines
(`data/labels/lines/`, copied into the training image, so new data always
arrives through Git), or when someone clicks **Run workflow**.

1. **check** (always, free): unit tests for the training steps and the
   submission script; `steps.py prepare` checks the labels (no posting in two
   splits, every human test label stays in the test split); the pipeline compiles.
2. **retrain** (once the `ML_*` repository variables exist): builds the
   training image tagged with the commit SHA, pushes it, and runs the Vertex AI
   pipeline **prepare → train → evaluate**, waiting for the result
   (`cloud/submit_line_classifier.py`).
3. **Validation gate**: `evaluate` scores the model on the 1,441 human-labelled
   test lines and fails the run when F1 is below `min_f1` (0.88 by default,
   adjustable for a manual run). A failed gate turns the workflow red, and the
   job summary says the model was not accepted, with a link to the Vertex run.

The pipeline trains model 1 (TF-IDF + logistic regression), which needs no
GPU. Deploying an accepted model to the classifier service is the next step.

One-time setup in the ML project (owner, Cloud Shell):
`bash scripts/setup_ml_retraining_gcp.sh`. It moves the GitHub provider to
`main`, creates `careergraph-ml-ci` with only the rights listed in the script,
and prints the seven repository variables to add.

### First Vertex preprocessing run

1. Submit a Vertex AI Pipeline run in `ms3-run-513900`, region `us-central1`,
   with `pipeline_root=gs://ms3_data_ingestion/vertex-pipelines`, runtime service
   account `ingestion-pipeline@ms3-run-513900.iam.gserviceaccount.com`, template
   `gs://ms3_data_ingestion/careergraph/specs/preprocess_pipeline.yaml`, and:

   ```text
   store          = gs://ms3_data_ingestion/careergraph
   tracker_run_id = tracker-manual-42166462613-1
   run_id         = preprocess_tracker_manual_42166462613_1
   ```

2. In Vertex AI Pipelines, inspect all six task statuses. In GCS, open
   `careergraph/runs/preprocess_tracker_manual_42166462613_1/summary.json`.
   Confirm `export_job_count`, `export_status_counts`,
   `export_empty_description_count`, `prepared_job_count`, `change_counts`,
   `source_checked_count`, `source_unresolved_count`,
   `source_unresolved_by_reason`, `decision_counts`, queue lengths,
   and that `prepared/current.json` points to this run. The first run is a
   baseline: its jobs will mainly be `new`.
3. After the next Tracker export exists, submit a **new** `run_id` pinned to that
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
