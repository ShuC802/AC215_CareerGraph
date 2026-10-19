# Run the MS2 submission

From the repository root, after the one-time authentication below:

```sh
sh scripts/run_ms2.sh
```

Open **http://127.0.0.1:8080**, choose **Use a sample resume**, click **Continue**,
select **Data Analyst / Internship**, and click **View matches**. The sample is synthetic and
safe to use in a demonstration. Preliminary candidates appear before detailed
matching completes. First-time cloud requests can take several minutes.

## One-time prerequisites

1. Install Git, Docker Desktop with Docker Compose, and the Google Cloud CLI.
   Use Terminal on macOS/Linux or **Git Bash on Windows** for this guide. The
   startup command uses the shell supplied with Git Bash; it does not require
   Make or host Python, Node, uv, or Tesseract. Start Docker Desktop.
2. Configure a GCP project that your account is authorized to use, with billing,
   Vertex AI, and the `gpt-oss-120b-maas` Model Garden API service enabled. See
   [GCP setup](GCP_SETUP.md). The recorded submission run used project ID
   **`ap-215`**; this identifies the evidence and does not grant access. Other
   reviewers should use their own authorized project.
3. Authenticate and create the ignored local configuration:

   ```sh
   PROJECT_ID='YOUR_PROJECT_ID'
   gcloud auth login
   gcloud config set project "$PROJECT_ID"
   gcloud auth application-default login
   gcloud auth application-default set-quota-project "$PROJECT_ID"
   printf 'GCP_PROJECT_ID=%s\n' "$PROJECT_ID" > .env
   ```

4. Point Docker at your Application Default Credentials (ADC), without copying
   the credential into the repository. On macOS/Linux:

   ```sh
   export GOOGLE_APPLICATION_CREDENTIALS_FILE="$HOME/.config/gcloud/application_default_credentials.json"
   ```

   On Windows Git Bash, use the absolute Windows path shown by ADC login; a
   typical installation uses the following (replace the username):

   ```sh
   export GOOGLE_APPLICATION_CREDENTIALS_FILE='C:/Users/YOUR_USERNAME/AppData/Roaming/gcloud/application_default_credentials.json'
   ```

   Set this variable again in each new terminal. `compose.local.yaml` mounts
   the file read-only. The project setting stays in the ignored `.env` file.

## What the single command does

`scripts/run_ms2.sh` uses the fixed Compose project name `careergraph-ms2` for
both steps. It first builds the API image, starts healthy PostgreSQL/pgvector,
and runs `retrieve.py prepare-rag`. Only if preparation succeeds does it build
and start the API/frontend and wait for API/database health. A failed
preparation exits immediately; rerunning the same command resumes preparation.
The API and frontend containers are recreated together so nginx resolves the
current API address after a rebuild; named volumes retain the index and runs.
Run this before a demonstration: restarting the API interrupts any active match.

The first run embeds **1,038 source chunks from 239 jobs** through Vertex
`gemini-embedding-001` (768 dimensions), so it needs internet access and makes
billable calls to your configured project. Preparation commits each complete
job and reuses unchanged chunks after an interruption. Later starts reuse all
1,038 unchanged vectors without further document-embedding calls. Allow roughly
10–20 minutes for a cold build/index; Docker caches and Vertex latency vary.
Do not run two preparation commands for the same project simultaneously.

The API image already contains the fixed `snap_2026-10-14` job snapshot, current
parsed requirements, and saved job vectors. It does not reparse every job or
regenerate the original job-vector index at startup. Chunk context supplements
the existing shortlist; all parsed requirements still reach the matcher. See
[data versioning](DATA_VERSIONING.md) and the
[processed snapshot manifest](../data/processed/refresh_manifest.json).

The locked Python environment is `src/api-service/pyproject.toml` plus its
`uv.lock`; the API image installs it with `uv sync --locked --no-dev`. The
frontend is static React assets served by nginx and has no Python environment.
PostgreSQL uses `pgvector/pgvector:0.8.2-pg17` and is accessible only inside the
Compose network. Its local demo password is not a deployment credential.

## Check the result and stop

```sh
docker compose -p careergraph-ms2 -f compose.yaml -f compose.local.yaml -f compose.rag.yaml ps
curl --fail http://127.0.0.1:8080/api/health
docker compose -p careergraph-ms2 -f compose.yaml -f compose.local.yaml -f compose.rag.yaml logs --tail=100 api
```

Health should return `{"ok":true,"api_version":"progressive-v1"}`. This checks
the app/proxy; the completed synthetic run checks model access and retrieval.
Saved runs include the resume profile, preferences, shortlist, retrieved source
context, requirement matches, and final report in the `runtime-data` volume.
The committed [submission evidence](../deliverables/README.md) provides a
shareable example without needing to run the cloud services first.

Stop this submission stack while preserving its index and saved runs:

```sh
docker compose -p careergraph-ms2 -f compose.yaml -f compose.local.yaml -f compose.rag.yaml down
```

Do not add `--volumes` unless you intend to delete both saved runs and the chunk
index. The original job-only startup remains available through the root
README; it uses neither this script nor the pgvector overlay.

## Existing local stacks

Port 8080 must be free. For an already configured alternative Compose project,
set `COMPOSE_PROJECT_NAME` before invoking the script. Extra Compose flags are
passed to both steps; for example, an additional `-f ports.local.yaml` can use
a locally maintained port override. Keep the same project name and file flags
when inspecting or stopping that stack. Do not change project names between
preparation and application startup: they identify different saved volumes.

A 403 from Vertex usually requires checking the chosen project, ADC identity,
API permissions, and enabled model service. A stale chunk-index error requires
rerunning the startup command after updating the source data. No credential,
uploaded resume, or generated runtime cache is included in the submission.
