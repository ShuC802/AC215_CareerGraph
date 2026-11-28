# CareerGraph

For the MS4 local classifier-first parsing logic, see
[src/jd-parser/README.md](src/jd-parser/README.md#ms4-local-classifier-first-logic).
It consumes saved classifier scores, applies additive rescue to low-score
lines, and separates candidate requirements, job conditions and technical
context. This local entry point is not connected to the daily cloud pipeline.

For the MS3 serverless Tracker-to-CareerGraph pipeline, see
[cloud/README.md](cloud/README.md). The Docker Compose instructions below
continue to run the fixed 239-job development baseline.

The MS3 line-classifier model 3 has a completed five-epoch Vertex AI training
run with W&B metrics and a model artifact. The [training reproduction guide](cloud/line_classifier_train/README.md)
records the successful Job, input hashes, fixed GPU container configuration,
and commands for a new run. This training workflow is separate from the
preprocessing pipeline. The completed model is deployed to Cloud Run as the
`ms3-model` line-classification API; JD parsing has not been connected to it.
The [line-classifier serving guide](cloud/line_classifier_serve/README.md)
documents the exported full-run model, HTTP API, container build, deployment,
and a verified `/predict` request.

CareerGraph matches one uploaded resume and selected job preferences against a
fixed snapshot of 239 early-career DA, DS, MLE, and DE jobs. The demo shows
retrieved candidates while detailed matching runs, then displays up to eight
evidence-linked recommendations.

## Milestone 3 deliverables

Compared with Milestone 2's local Docker Compose demo and fixed 239-job
snapshot, this branch adds a Tracker-export preprocessing pipeline on Vertex AI,
three JD-line classifier experiments tracked in W&B, a completed five-epoch
Vertex training run for Model 3, and a Cloud Run prediction API. The
preprocessing queue is **not yet connected** to the classifier or JD parser;
the deployed API classifies JD lines but does not parse a full JD into
structured requirements.

This branch also adds a three-step Vertex AI pipeline (prepare, train,
evaluate) for classifier Model 1 and an experimental skill co-occurrence
library. Neither is connected to the deployed Cloud Run API. The local app
shows the library's output as a "Related skills" line on each job card and
serves it on one experimental API route.

| Deliverable | Reproduction or access |
| --- | --- |
| Training and experiment tracking | [Vertex/W&B reproduction guide](cloud/line_classifier_train/README.md): build the locked training image, record its digest, submit a GPU CustomJob with the pinned BGE revision and W&B Secret Manager key. The completed five-epoch job is `4745518925947600896`; [its W&B run](https://forge.coreweave.com/wandb/jasperrrliu-harvard-university/ms3-run/runs/rbj0y7z7) records metrics and a model artifact. [Classifier experiments](src/line-classifier/README.md) distinguish original results from later reruns. |
| Vertex ML pipeline | [Preprocessing run guide](cloud/README.md#first-vertex-preprocessing-run): publish the six-task image and spec from `ms4-jasper`, then submit the spec in `us-central1` using the documented GCS paths, service account, and parameters. The workflow does not automatically submit a Vertex run. |
| Vertex training pipeline | [Pipeline guide](cloud/line_classifier_train/README.md#pipeline-prepare-train-evaluate): three steps check the labelled lines, train Model 1 (TF-IDF and logistic regression), and score it on the human-labelled test lines. The run fails when test F1 is below `0.88`. Run `careergraph-line-classifier-20261113234627` completed in a team member's own GCP project (`ap-215`) with test F1 `0.9048`, under a service account limited to Vertex AI and one bucket. It trains Model 1, not the deployed Model 3, and nothing starts it automatically. |
| Cloud Run deployment | [Serving guide](cloud/line_classifier_serve/README.md#deploy-in-the-google-cloud-console): stage the exported five-epoch model, build the image with Cloud Build, and deploy its pinned digest with 2 CPUs, 4 GiB memory, port 8080, concurrency 1. The deployed service is `ms3-model` in `us-central1`. |
| API | `GET /health` checks readiness; `POST /predict` accepts JSON with `description_text` and returns each line's score and `keep` decision. The request below uses the deployed service. |
| Monitoring | Cloud Run sends HTTP request logs, prediction line count and duration, and prediction exceptions to Cloud Logging. In Google Cloud Console, open **Cloud Run > ms3-model > Observability > Logs**; filter to the service or revision to inspect requests and errors. The server does not log the JD body. |
| API tests | Run `python -m unittest discover -s cloud/line_classifier_serve -p test_server.py -v` for the request contract; the deployed `/predict` response below is the live integration check. |

```bash
curl -sS -X POST 'https://ms3-model-553070656067.us-central1.run.app/predict' \
  -H 'Content-Type: application/json' \
  -d '{"description_text":"Requirements:\nExperience with Python and SQL"}'
```

The response is JSON with `model` and a `lines` array. Each line contains
`line_no`, `text`, `section_heading`, `is_heading` (`0` or `1`), `score`
(a value from 0 to 1), and `keep` (a Boolean based on the model's selected
threshold). For example, abbreviated scores from a live request:

```json
{
  "model": "careergraph-line-classifier-v1",
  "lines": [
    {"line_no": 1, "text": "Requirements:", "section_heading": "", "is_heading": 1, "score": 0.0044, "keep": false},
    {"line_no": 2, "text": "Experience with Python and SQL", "section_heading": "Requirements:", "is_heading": 0, "score": 0.9952, "keep": true}
  ]
}
```

`curl -sS 'https://ms3-model-553070656067.us-central1.run.app/health'`
returns `{"status":"ok"}` when the model is loaded. Invalid JSON or an
empty description returns HTTP `400`; a non-JSON content type returns `415`.

Submission index and screenshots: [Milestone 3 deliverables](deliverables/README.md).
Evidence includes [Model 3 training history in W&B](deliverables/wandb-model3-history.png),
[successful six-step Vertex preprocessing run](deliverables/vertex-preprocess-success.png),
[healthy Cloud Run revision](deliverables/cloud-run-service.png),
[deployed `/predict` response](deliverables/cloud-run-predict.png), and
[a job card with related skills](deliverables/related-skills-card.png).
The Vertex screenshot shows pipeline run
`careergraph-preprocess-run-tracker-2026-11-12-b135fcc5c3d7` with all six
steps completed. The deployed-response screenshot shows a real request to the
Cloud Run URL, not a local container test.

A training run tracked in W&B (Model 3, loss and validation F1 by epoch):

![Model 3 training run tracked in W&B](deliverables/wandb-model3-history.png)

The deployed Cloud Run service answering a `curl` request to `/predict`:

![Deployed predict endpoint answering a curl request](deliverables/cloud-run-predict.png)

**Experimental skill co-occurrence library:** [src/skill-factor](src/skill-factor/README.md)
ranks the skills that most often appear with the skills a posting lists. In
employer-grouped cross-validation its masked log loss is `0.2489`, against
`0.2784` for a frequency baseline. The local app shows the result as a
"Related skills (experimental)" line on each job card and serves it at
`POST /api/experimental/skill-predictions` ([details and example request](src/skill-factor/README.md#in-the-app)).
It is not part of the Cloud Run service or of a cloud workflow.

**Milestone 2:** start with the [submission index](deliverables/MS2-deliverables/SUBMISSION.md).
The [MS2 run guide](deliverables/MS2-deliverables/docs/RUN_MS2.md) starts the complete pgvector demo with one
command after GCP authentication: `sh scripts/run_ms2.sh`. Review the
[synthetic retrieval evidence](deliverables/MS2-deliverables/rag-demo/README.md) without cloud
access. The instructions below also preserve the original job-only demo.

## Requirements

- Windows or macOS with [Docker Desktop](https://docs.docker.com/desktop/) running
  Linux containers and Docker Compose. Install the version for your processor
  (Intel/AMD or Apple silicon).
- Git and the [Google Cloud CLI](https://cloud.google.com/sdk/docs/install).
- Your **own** GCP project with billing, Vertex AI API, and the selected Model
  Garden API service enabled. Your account needs permission to invoke the
  model and embedding APIs. Requests are charged to your project.
- Internet access for the first Docker build and for Vertex API calls.

The Docker path does **not** require host Python, Node.js, uv, or Tesseract.
Docker installs the Python dependencies and OCR engine in the API image. Do not
place an OpenAI API key or a Google service-account key in the repository.

## Run the original job-only demo with Docker Compose

### 1. Clone and authenticate (Windows and macOS)

Run these commands in PowerShell on Windows or Terminal on macOS:

```sh
git clone --branch milestone3 https://github.com/ShuC802/AC215_CareerGraph.git
cd AC215_CareerGraph
```

The repository is private, so GitHub may ask you to sign in. Each developer
uses their own GCP project. Create and configure yours with [GCP setup](deliverables/MS2-deliverables/docs/GCP_SETUP.md)
before continuing. Never use another team member's project ID for a local run.

### 2. Configure your local terminal

Replace `YOUR_PROJECT_ID` below with **your own project ID** (not its display
name). The only required `.env` value for this Compose setup is that project ID.
The Compose defaults use `openai/gpt-oss-120b-maas` for resume extraction and
matching, and the code uses `gemini-embedding-001` for resume retrieval. If the
team changes models, set `RESUME_MODEL` and `OPENAI_MODEL` in `.env` accordingly.

**Windows PowerShell:**

```powershell
$projectId = 'YOUR_PROJECT_ID'
gcloud auth login
gcloud config set project $projectId
gcloud auth application-default login
gcloud auth application-default set-quota-project $projectId
Set-Content -Path .env -Value "GCP_PROJECT_ID=$projectId"
$env:GOOGLE_APPLICATION_CREDENTIALS_FILE = "$env:APPDATA/gcloud/application_default_credentials.json"
```

**macOS Terminal (zsh/bash):**

```sh
PROJECT_ID='YOUR_PROJECT_ID'
gcloud auth login
gcloud config set project "$PROJECT_ID"
gcloud auth application-default login
gcloud auth application-default set-quota-project "$PROJECT_ID"
printf 'GCP_PROJECT_ID=%s\n' "$PROJECT_ID" > .env
export GOOGLE_APPLICATION_CREDENTIALS_FILE="$HOME/.config/gcloud/application_default_credentials.json"
```

`gcloud auth login` and Application Default Credentials (ADC) login are
separate. This code uses **your ADC login to obtain short-lived Google access
tokens** for both Vertex MaaS and embeddings. It does not use a static API key,
even though the OpenAI-compatible client calls its token argument `api_key`.
An OpenAI API key cannot replace the Google credential for this pipeline.

The environment variable points Compose to your own ADC file and must be set
again in a new terminal session. `compose.local.yaml` mounts that file read-only
inside the API container. `.env`, ADC credentials, and uploaded resumes are
excluded from Git and Docker build context.

### 3. Start the app (same command on both systems)

Start Docker Desktop first. From the repository root:

```sh
docker compose -f compose.yaml -f compose.local.yaml up -d --build
```

Open **http://127.0.0.1:8080**. Upload one PDF/DOCX (up to 10 MiB), or choose
the synthetic sample resume. Select one or more role families and levels and
click **View matches**. The first build downloads dependencies. A new detailed
match may take several minutes; the UI displays preliminary candidates and
completed job matches as they become available. Each checked job card also has
a "Related skills (experimental)" line. If the page looks unchanged after an
update, reload it once.

Useful commands, from the repository root:

```sh
docker compose -f compose.yaml -f compose.local.yaml ps
docker compose -f compose.yaml -f compose.local.yaml logs --tail=100 api
docker compose -f compose.yaml -f compose.local.yaml down
```

`down` keeps uploaded resumes, logs, and reports in the `runtime-data` Docker
volume. Use `down -v` only when you want to delete those saved demo runs.
If port 8080 is occupied, free that local port before starting Compose. For a
403 from Vertex, check the active Google account, project permissions, and
enabled model service in [GCP setup](deliverables/MS2-deliverables/docs/GCP_SETUP.md).

## Architecture

```text
Browser (127.0.0.1:8080)
  -> nginx /api proxy -> FastAPI (Compose-only port 8000)
      -> resume PDF/DOCX reading, OCR fallback, structured extraction
      -> role + level hard filter on the fixed job snapshot
      -> resume embedding, saved JD vectors, BM25 reranking
      -> requirement-level matching -> recommendation report
      -> related skills for each job card (experimental)
```

`src/frontend-app/` contains the React page and nginx configuration.
`src/api-service/` accepts uploads, runs the pipeline, and converts reports to
display cards. `src/resume-extractor/`, `src/retrieval/`, `src/matcher/`, and
`src/recommender/` implement the steps above. `src/jd-parser/` runs offline when
the job snapshot changes; it does not parse all JDs on each upload.
`src/skill-factor/` supplies the experimental "Related skills" line on each job
card; it does not change which jobs are recommended.

`data/jobs/job.json` is the fixed 239-job source snapshot
(`snap_2026-10-14`). `data/processed/jd_requirements.jsonl` and
`data/processed/job_embeddings.jsonl` are prepared inputs to the online flow.
`data/processed/careergraph.sqlite` is a versioned handoff snapshot; the demo
API currently reads the JSON/JSONL files. New jobs require updated parses and
vectors before rebuilding the API image. The default setup compares against
saved job vectors in memory. The optional [RAG setup](src/retrieval/README.md#chunk-context-with-pgvector)
preserves that shortlist and adds source-passage retrieval from pgvector before matching.

`schemas/` defines shared data contracts. **`shared/` is required at runtime:**
it contains the Vertex/LLM client and matching-time alias lookup; its SQLite
store and connectivity script also support offline data work. The archived MS2
documentation is **not required to run the app**. It holds the [request contract](deliverables/MS2-deliverables/docs/REQUEST_CONTRACT.md),
[data versioning](deliverables/MS2-deliverables/docs/DATA_VERSIONING.md), [GCP setup](deliverables/MS2-deliverables/docs/GCP_SETUP.md), and
[optional VM deployment plan](deliverables/MS2-deliverables/docs/COMPOSE_GCP_VM.md).
It remains in the repository for reproducibility and team handoff.

The two original alias candidates remain in `data/alias-candidates/`.
Extraction keeps raw skills and source quotes; alias lookup occurs during
matching. User role and level selections are an independent request input.

## What this submission implements

- Connected resume upload, role/level selection, progressive match display,
  and saved-run replay in a React + FastAPI demo.
- PDF/DOCX resume reading with OCR fallback; preprocessed JD requirements and
  vectors for the fixed 239 jobs.
- Hard filtering, embedding/BM25 candidate retrieval, detailed matching, and
  evidence-linked Apply/Reframe/Build/Needs review recommendations.
- An experimental "Related skills" line on each job card, from skill
  co-occurrence counts in the job snapshot (added in Milestone 3).
- A versioned SQLite job/parse snapshot and locked Python dependencies for the
  API container. Local Compose uses the same repository on Windows and macOS
  with OS-specific ADC paths.

The API uses one queued background worker. A first-time run can still take
minutes, and the demo has no application-level user accounts. VM/Cloud Run
deployment is not part of this local Compose setup. To enable pgvector on this
branch, use the [one-command MS2 run guide](deliverables/MS2-deliverables/docs/RUN_MS2.md).
Preparation embeds source chunks through your
own GCP project, then reuses them. Existing job embeddings and ranking are preserved.

Milestone 2 screenshots and evidence from a completed request are in the
[MS2 archive](deliverables/MS2-deliverables/README.md).

## Continuous integration

[GitHub Actions](.github/workflows/ci.yml) runs on pull requests targeting
`main`, `integrated`, `rag`, `milestone2`, or `milestone3`, pushes to those branches, and manual runs. It checks
the eight offline test suites with Python 3.12 and locked dependencies, compiles
both Vertex AI pipeline definitions, and
independently builds the Docker images and checks the frontend and API proxy.
Any failing test fails CI; every suite still runs so its result is visible.

CI does not require GitHub secrets or GCP credentials. It uses a placeholder
project ID for container startup and does not submit resumes or invoke models.
Live model access and recommendation quality still need a separate manual test.
There is no deployment or image publishing step.

Both jobs use standard Linux runners, cancel superseded runs, and have time
limits. No artifacts or dependency caches are uploaded. Private-repository
runs use the repository owner's included GitHub Actions allowance; overage
depends on that account's billing settings.

To run the same offline tests locally from the repository root with `uv`:

```sh
uv sync --locked --project src/api-service --group dev --python 3.12
uv sync --locked --project src/job-pipeline --extra test --extra compile --python 3.12
uv sync --locked --project src/skill-factor --group dev --python 3.12
test_status=0
uv run --no-sync --project src/job-pipeline python -m pytest -q src/job-pipeline/tests || test_status=1
uv run --no-sync --project src/api-service python -m pytest -q cloud/line_classifier_train/test_steps.py || test_status=1
uv run --no-sync --project src/skill-factor python -m pytest -q src/skill-factor/tests || test_status=1
for suite in api-service resume-extractor jd-parser matcher recommender; do
  uv run --no-sync --project src/api-service python -m pytest -q "src/$suite/tests" || test_status=1
done
(exit "$test_status")
```

Keep the suites in separate Python processes because some components reuse
module names. `job-pipeline` and `skill-factor` have their own environments.
