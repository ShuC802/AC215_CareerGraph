# CareerGraph

CareerGraph matches one uploaded resume and selected job preferences against a
fixed snapshot of 239 early-career DA, DS, MLE, and DE jobs. The demo shows
retrieved candidates while detailed matching runs, then displays up to eight
evidence-linked recommendations.

## Requirements

- Windows or macOS with [Docker Desktop](https://docs.docker.com/desktop/) running
  Linux containers and Docker Compose. Install the version for your processor
  (Intel/AMD or Apple silicon).
- Git and the [Google Cloud CLI](https://cloud.google.com/sdk/docs/install).
- Access to the `ms2-run` GCP project, the enabled Vertex model service, and
  permission to invoke the model and embedding APIs. Requests can incur charges.
- Internet access for the first Docker build and for Vertex API calls.

The Docker path does **not** require host Python, Node.js, uv, or Tesseract.
Docker installs the Python dependencies and OCR engine in the API image. Do not
place an OpenAI API key or a Google service-account key in the repository.

## Run locally with Docker Compose

### 1. Clone and authenticate (Windows and macOS)

Run these commands in PowerShell on Windows or Terminal on macOS:

```sh
git clone --branch integrated https://github.com/ShuC802/careergraph.git
cd careergraph
gcloud auth login
gcloud config set project ms2-run
gcloud auth application-default login
gcloud auth application-default set-quota-project ms2-run
```

The repository is private, so GitHub may ask you to sign in. The `gcloud`
login and Application Default Credentials (ADC) login are separate. The project
must have Agent Platform API and the selected Model Garden API service enabled;
see [GCP setup](docs/GCP_SETUP.md) for access details.

### 2. Configure your local terminal

The only required `.env` value for this Compose setup is the GCP project ID.
The Compose defaults use `openai/gpt-oss-120b-maas` for resume extraction and
matching, and the code uses `gemini-embedding-001` for resume retrieval. If the
team changes models, set `RESUME_MODEL` and `OPENAI_MODEL` in `.env` accordingly.

**Windows PowerShell:**

```powershell
Set-Content -Path .env -Value 'GCP_PROJECT_ID=ms2-run'
$env:GOOGLE_APPLICATION_CREDENTIALS_FILE = "$env:APPDATA/gcloud/application_default_credentials.json"
```

**macOS Terminal (zsh/bash):**

```sh
printf 'GCP_PROJECT_ID=ms2-run\n' > .env
export GOOGLE_APPLICATION_CREDENTIALS_FILE="$HOME/.config/gcloud/application_default_credentials.json"
```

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
completed job matches as they become available.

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
enabled model service in [GCP setup](docs/GCP_SETUP.md).

## Architecture

```text
Browser (127.0.0.1:8080)
  -> nginx /api proxy -> FastAPI (Compose-only port 8000)
      -> resume PDF/DOCX reading, OCR fallback, structured extraction
      -> role + level hard filter on the fixed job snapshot
      -> resume embedding, saved JD vectors, BM25 reranking
      -> requirement-level matching -> recommendation report
```

`src/frontend-app/` contains the React page and nginx configuration.
`src/api-service/` accepts uploads, runs the pipeline, and converts reports to
display cards. `src/resume-extractor/`, `src/retrieval/`, `src/matcher/`, and
`src/recommender/` implement the steps above. `src/jd-parser/` runs offline when
the job snapshot changes; it does not parse all JDs on each upload.

`data/jobs/job.json` is the fixed 239-job source snapshot
(`snap_2026-10-14`). `data/processed/jd_requirements.jsonl` and
`data/processed/job_embeddings.jsonl` are prepared inputs to the online flow.
`data/processed/careergraph.sqlite` is a versioned handoff snapshot; the demo
API currently reads the JSON/JSONL files. New jobs require updated parses and
vectors before rebuilding the API image. The current code compares against
saved job vectors in memory; it does not run a vector database.

`schemas/` defines shared data contracts. **`shared/` is required at runtime:**
it contains the Vertex/LLM client and matching-time alias lookup; its SQLite
store and connectivity script also support offline data work. `docs/` is **not
required to run the app**. It holds the [request contract](docs/REQUEST_CONTRACT.md),
[data versioning](docs/DATA_VERSIONING.md), [GCP setup](docs/GCP_SETUP.md), and
[optional VM deployment plan](docs/COMPOSE_GCP_VM.md). Keep it in the repository
for reproducibility and team handoff.

The two original alias candidates remain in `data/alias-candidates/`.
Extraction keeps raw skills and source quotes; alias lookup occurs during
matching. User role and level selections are an independent request input.

## What this integrated branch implements

- Connected resume upload, role/level selection, progressive match display,
  and saved-run replay in a React + FastAPI demo.
- PDF/DOCX resume reading with OCR fallback; preprocessed JD requirements and
  vectors for the fixed 239 jobs.
- Hard filtering, embedding/BM25 candidate retrieval, detailed matching, and
  evidence-linked Apply/Reframe/Build/Needs review recommendations.
- A versioned SQLite job/parse snapshot and locked Python dependencies for the
  API container. Local Compose uses the same repository on Windows and macOS
  with OS-specific ADC paths.

The API uses one queued background worker. A first-time run can still take
minutes, and the demo has no application-level user accounts. The VM/Cloud Run
deployment and a vector database are not part of this local Compose setup.
