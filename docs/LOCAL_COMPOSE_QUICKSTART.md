# Run CareerGraph from a clean Git checkout (Windows)

This path uses **Docker Compose on your own computer**. You do not need a GCP
VM, Cloud Run, Python, Node.js, or Tesseract installed on the host. You do need
Git, Docker Desktop with Compose, Google Cloud CLI, a browser, and access to the
team's `ms2-run` Google Cloud project. Docker downloads Linux images and Python
packages during the first build, so the computer needs internet access.

## 1. Get the integrated branch

In a new PowerShell terminal, choose any folder you control and run:

```powershell
git clone --branch integrated https://github.com/ShuC802/careergraph.git
cd careergraph
git branch --show-current
```

The final command should print `integrated`. The repository is private; GitHub
may ask you to authenticate. Do not put a GitHub token in `.env` or in this
project's files.

## 2. Confirm the local prerequisites

Start Docker Desktop and wait for its engine to be ready. In the same terminal:

```powershell
docker --version
docker compose version
gcloud --version
```

If a command is missing, install Docker Desktop or Google Cloud CLI first, then
reopen the terminal. Docker Desktop should be set to Linux containers.

## 3. Set the project and local Google credentials

Log in with the Google account authorized for `ms2-run`. `gcloud auth login`
and Application Default Credentials are distinct, so perform both on a fresh
machine:

```powershell
gcloud auth login
gcloud config set project ms2-run
gcloud auth application-default login
gcloud auth application-default set-quota-project ms2-run
```

The Agent Platform API and the selected Model Garden API service must already
be enabled in `ms2-run`, and this account needs permission to invoke the model
and embedding endpoints. See [`GCP_SETUP.md`](GCP_SETUP.md) if access is denied.
The models in this checkout are `openai/gpt-oss-120b-maas` for resume extraction
and detailed matching and `gemini-embedding-001` for resume retrieval. API
requests may incur charges in `ms2-run`.

## 4. Create local configuration

From the repository root:

```powershell
Copy-Item .env.example .env
(Get-Content .env) -replace 'YOUR_PROJECT_ID', 'ms2-run' | Set-Content .env
$env:GOOGLE_APPLICATION_CREDENTIALS_FILE = "$env:APPDATA/gcloud/application_default_credentials.json"
```

`.env` is ignored by Git. It should contain a project ID and model names only,
never a long-lived API key. The local Compose override mounts the ADC file
read-only into the API container; the file is excluded from the Docker build
context. Set `GOOGLE_APPLICATION_CREDENTIALS_FILE` again in each new PowerShell
session used to start Compose.

## 5. Start and use the demo

```powershell
docker compose -f compose.yaml -f compose.local.yaml up -d --build
```

The first build downloads dependencies; later starts reuse built images. Open
`http://127.0.0.1:8080`. Select the included synthetic resume or upload one
PDF/DOCX (10 MiB maximum), choose one or more role families and levels, then
click **View matches**. The page shows preliminary candidates before detailed
matching finishes. A first-time detailed run may still take several minutes.
Only the web server is bound to your computer's loopback address; the API is
reachable through `/api` and is not published on a separate host port.

## 6. Inspect or stop

```powershell
docker compose -f compose.yaml -f compose.local.yaml ps
docker compose -f compose.yaml -f compose.local.yaml logs --tail=100 api
docker compose -f compose.yaml -f compose.local.yaml down
```

`down` retains the named `runtime-data` volume, including uploaded resumes,
logs, and saved reports. If you want to remove those local demo records, use
`docker compose -f compose.yaml -f compose.local.yaml down -v` after deciding
that you no longer need them. Do not upload the volume or any real resume to
GitHub.

## If setup fails

- **Docker engine unavailable:** open Docker Desktop and wait until it says the
  engine is running, then repeat step 5.
- **ADC file missing:** repeat `gcloud auth application-default login` and set
  `GOOGLE_APPLICATION_CREDENTIALS_FILE` in the current PowerShell session.
- **403 from Vertex:** confirm the active Google account, project `ms2-run`,
  enabled model service, and required project permissions in `GCP_SETUP.md`.
- **Port 8080 occupied:** stop the other local service before starting Compose;
  this demo intentionally binds only to `127.0.0.1:8080`.
- **A run fails after upload:** check the API logs above. Per-run stage logs and
  results are stored in the `runtime-data` Docker volume.
