# Testing and continuous integration

CareerGraph is tested at three levels. Every level runs without Google Cloud
credentials, so the same checks work on a laptop, on a teammate's machine, and
in GitHub Actions.

| Level | What it proves | Tool | Where |
|---|---|---|---|
| Unit | One function or module behaves correctly on its own | pytest | `*/tests/test_*.py` next to each component, `shared/tests/` |
| Unit (frontend) | One React component shows the right thing for given props | Node.js test runner (`node --test`), no extra packages | `src/frontend-app/app.test.mjs` |
| Integration | Components work together through their real interfaces (API → retrieval → matcher subprocess → recommender subprocess → saved run files) | pytest + FastAPI `TestClient` | `src/api-service/tests/test_offline_flow.py`, `test_app.py`, `test_rag_handoff.py` |
| Integration (HTTP) | The running API container answers real HTTP requests correctly: health, catalog, input validation (422), unknown runs (404), and a full sample run to job cards | pytest + Python `urllib` (no app code imported) | `tests/integration/test_api_http.py` |
| System (end to end) | A user can finish the main task in a real browser against the real containers | Playwright (Chromium) | `tests/e2e/test_user_flow.py` |

Static checks run before the tests: **ruff** for Python (`ruff.toml`) and
**ESLint** for the frontend (`src/frontend-app/eslint.config.js`).

## Offline demo mode (why the tests need no credentials)

The live app calls Vertex AI for resume extraction, embeddings, and the LLM
judge. CI has no credentials and should not spend money, so the API has an
offline demo mode, controlled by `CAREERGRAPH_OFFLINE`:

| Value | Behavior |
|---|---|
| `1` / `true` | Always offline |
| `auto` (Docker Compose default) | Offline when `GCP_PROJECT_ID` is not set |
| `0` or unset (plain `uvicorn`) | Normal online mode |

In offline mode the app:

- uses the synthetic sample resume profile in `data/demo/` instead of calling the resume extractor, and refuses uploaded files with a clear message (HTTP 422);
- shortlists jobs with BM25 keyword ranking only (no embedding call);
- runs the matcher with `--offline`: deterministic rules still decide requirements, and requirements that need the LLM judge are marked *uncertain*, so cards show **Needs review**;
- reports `"mode": "offline"` from `GET /health`, and the frontend shows a banner explaining this.

Offline results are for demos and tests. They are not a measure of
recommendation quality, which still needs the online model.

## What the tests cover

| Area | Main tests |
|---|---|
| Resume reading and extraction | `src/resume-extractor/tests/test_document_reader.py` (PDF/DOCX, invalid files, page limit), `test_extract.py` (line references, retry rules) |
| JD parsing | `src/jd-parser/tests/` (clause routing, classifier-first selection, narrow rescue, heading/OR context, grounded classified parser and output validation) |
| Retrieval | `src/api-service/tests/test_offline_retrieval.py` (role filter, ranking, empty pool, empty resume), `test_rag_handoff.py` (pgvector, runs when a database is available) |
| Matching and recommendations | `src/matcher/tests/` (147 cases incl. profile fixtures), `src/recommender/tests/` |
| Kubernetes deployment | `deploy/test_program.py`: the Pulumi program run with mocked Google Cloud (api pods use the commit image and the shared run store, only the frontend is public, pods get access through Workload Identity, run bucket is private with 7-day deletion). Run by hand: it needs the Pulumi packages, which are not in CI |
| Shared infrastructure | `shared/tests/test_job_store.py` (snapshot import, hash checks, saved parses), `test_llm_client.py` (JSON parsing, cache, rate-limit backoff with a fake client) |
| API | `src/api-service/tests/test_app.py` (endpoints, validation, progressive results; the plan across jobs counts only trusted jobs within reach; the non-US location warning is checked against every location in the baseline jobs), `test_offline_flow.py` (full sample run end to end, saved-run reuse, upload refusal, mode switch), `test_skill_predictions.py` (related-skills routes and the card line) |
| Boilerplate filter | `src/api-service/tests/test_boilerplate.py`: 16 real boilerplate quotes are removed, 8 real requirements that share words with them are kept; `test_offline_flow.py` checks no boilerplate reaches the matcher |
| Job catalog releases | `src/api-service/tests/test_release_flow.py`: the app reads jobs from a published release (`CAREERGRAPH_DATA_STORE`), pins it per request, rejects tampered files; related skills are fitted on the release, and a release too small to fit gives no related skills and the fit is tried only once; see `src/api-service/RELEASE_CONTRACT.md` |
| Frontend components | `src/frontend-app/app.test.mjs` (12 tests): job card (action, coverage, notes, related skills), plan panel (counts, empty state, offline sentence), matches page (stage name, error, when the plan is shown, saved result), preferences (role and level required), resume step (PDF/DOCX up to 10 MB, upload disabled offline). The polling in `App` is covered only by the browser tests |
| Browser | `tests/e2e/test_user_flow.py`: continue is blocked until a resume is chosen; offline banner shown; role and level are required; the sample resume produces job cards with a valid action badge and job link; the plan across jobs (or its empty state) appears when matching is complete; going back keeps preferences |
| Pipelines | `src/job-pipeline/tests/` (including Workday source retrieval and lifecycle/quality-gate regression), `cloud/line_classifier_train/test_steps.py`, `src/skill-factor/tests/`, plus compiling both Vertex AI pipeline definitions |
| Classifier serving | `cloud/line_classifier_serve/test_server.py` (real local HTTP server with a fake model; request validation and prediction response; no model weights or cloud calls) |
| Classifier client | `src/job-pipeline/tests/test_classifier.py` (real fake HTTP endpoints, bounded retries, complete source validation, model-aware cache, optional backup, concurrent cache writes); [client guide](src/job-pipeline/CLASSIFIER.md) |
| Prepared parsing (C) | `test_prepared_parsing.py` and `test_parsing_llm.py` in pipeline tests: authoritative queue, frozen versions, resume/reuse, carry-forward, mixed failures, actual worker termination/crash, level policy and real OpenAI-compatible fake HTTP; adapters are test-only, with production D intentionally absent. [Guide](src/job-pipeline/PARSING.md) |

Tests that need PostgreSQL with pgvector are skipped locally unless
`RETRIEVAL_TEST_DATABASE_URL` is set; CI starts a pgvector service so they run there.
To run them locally, start the same database and set the variable before the
test commands below (the database tests are then no longer skipped):

```sh
docker run -d --name cg-pgvector -p 127.0.0.1:5432:5432 -e POSTGRES_DB=careergraph -e POSTGRES_USER=careergraph -e POSTGRES_PASSWORD=careergraph pgvector/pgvector:0.8.2-pg17
```

bash: `export RETRIEVAL_TEST_DATABASE_URL=postgresql://careergraph:careergraph@127.0.0.1:5432/careergraph`

PowerShell: `$env:RETRIEVAL_TEST_DATABASE_URL = "postgresql://careergraph:careergraph@127.0.0.1:5432/careergraph"`

Remove the database afterwards with `docker rm -f cg-pgvector`.

## Coverage

Coverage is measured over the backend packages listed in `.coveragerc`
(API service, retrieval, matcher, recommender, resume extractor, JD parser,
`shared/`, `schemas/`). Test files and offline evaluation scripts are excluded.
The suites run in separate processes and append to one report. CI fails if total
coverage drops below **70%**.

The CI summary and uploaded `coverage-report` artifact contain the coverage for
the current commit (about 75% on the MS4 code). The total must remain at least
**70%**. Pipeline and serving suites also run, but are outside the backend
coverage denominator configured in `.coveragerc`.

### Modules without automated tests (and why)

These files are inside the coverage scope but have 0% or low coverage. They are
counted in the total (not excluded), so the 70% is measured honestly.

| File | Coverage | What it is | Why it has no automated test / how it is checked |
|---|---|---|---|
| `src/jd-parser/evaluate_jd_run.py`, `run_experiment.py` | 0% | Offline evaluation scripts that compare parser versions against hand labels | Research scripts run by hand; their output tables are in `src/job-pipeline/EVALUATION.md`. The parser code they call is tested |
| `src/resume-extractor/run_batch.py` | 0% | Batch-extracts many resumes with the live model | Needs Vertex AI credentials and costs money; the single-resume path it loops over is tested in `test_extract.py` |
| `src/recommender/report.py`, `run_fixtures.py` | 0% (as files) | Command-line wrappers around `recommender.py` | `report.py` is run as a subprocess by every API flow test (`test_offline_flow.py`), which coverage in a child process does not record; `recommender.py` itself is 97% |
| `src/api-service/worker.py` | 0% | Cloud Tasks worker for a Cloud Run setup; not used by Docker Compose or Kubernetes | Kept for reference. The Kubernetes path (shared run store, any pod answers) is tested in `test_offline_flow.py::test_shared_run_store_lets_any_replica_answer` |
| `schemas/validate.py` | 0% | Command-line schema checker for data files | Run by hand on new data; the Pydantic models it uses are 96% covered |
| `shared/llm_client.py` | ~47% | Wrapper around the Vertex AI OpenAI-compatible endpoint | JSON parsing, cache and rate-limit backoff are tested with a fake client; real network calls need credentials |
| `src/retrieval/chunk_store.py`, `retrieve.py` (vector part) | ~55–66% | pgvector storage and embedding search | Database tests run in CI (pgvector service) but are skipped locally without a database; the embedding call needs credentials |
| `src/line-classifier/` training scripts, Colab notebook | not in scope | Model training and labeling tools | Run by hand or in Vertex AI; the training step and serving container have their own suites (`cloud/line_classifier_*`) |


## Run locally

All commands run from the repository root. Install `uv` once
(<https://docs.astral.sh/uv/>). Commands are the same in PowerShell and bash,
except loops (both versions shown).

**1. Lint**

```sh
uvx ruff@0.15.2 check .
cd src/frontend-app; npm ci; npm run lint; cd ../..
```

**2. Unit + integration tests with coverage**

```sh
uv sync --locked --project src/api-service --group dev --python 3.12
```

bash:

```sh
rm -f .coverage .coverage.*
for suite in shared/tests src/api-service/tests src/resume-extractor/tests src/jd-parser/tests src/matcher/tests src/recommender/tests; do
  uv run --no-sync --project src/api-service python -m pytest -q "$suite" --cov --cov-config=.coveragerc --cov-append --cov-report=
done
uv run --no-sync --project src/api-service coverage report --rcfile=.coveragerc --fail-under=70
```

PowerShell:

```powershell
Remove-Item .coverage, .coverage.* -ErrorAction SilentlyContinue
foreach ($suite in "shared/tests","src/api-service/tests","src/resume-extractor/tests","src/jd-parser/tests","src/matcher/tests","src/recommender/tests") {
  uv run --no-sync --project src/api-service python -m pytest -q $suite --cov --cov-config=.coveragerc --cov-append --cov-report=
}
uv run --no-sync --project src/api-service coverage report --rcfile=.coveragerc --fail-under=70
```

Add `coverage html --rcfile=.coveragerc` to get a browsable report in `htmlcov/`.

The pipeline suites use their own environments:

```sh
uv sync --locked --project src/job-pipeline --extra test --extra compile --python 3.12
uv run --no-sync --project src/job-pipeline python -m pytest -q src/job-pipeline/tests
uv run --no-sync --project src/api-service python -m pytest -q cloud/line_classifier_train/test_steps.py
uv run --no-sync --project src/api-service python -m pytest -q cloud/line_classifier_serve/test_server.py
uv sync --locked --project src/skill-factor --group dev --python 3.12
uv run --no-sync --project src/skill-factor python -m pytest -q src/skill-factor/tests
```

**3. Frontend unit tests** (needs Node.js; no `npm ci`; checked with Node.js 20, 22, 24 and 25)

```sh
cd src/frontend-app; node --test app.test.mjs; cd ../..
```

**4. HTTP integration and browser system tests**

Start the app in offline mode (Docker Desktop running), then run the HTTP
tests against the API port and Playwright against the frontend:

```sh
docker compose up -d --build --wait
uv sync --locked --project tests/integration
uv run --no-sync --project tests/integration python -m pytest -v tests/integration
uv sync --locked --project tests/e2e
uv run --no-sync --project tests/e2e playwright install chromium
uv run --no-sync --project tests/e2e python -m pytest -q tests/e2e
docker compose down
```

If your `.env` sets `GCP_PROJECT_ID`, Compose starts in online mode; set
`CAREERGRAPH_OFFLINE=1` first (`$env:CAREERGRAPH_OFFLINE="1"` in PowerShell,
`export CAREERGRAPH_OFFLINE=1` in bash). To test against the dev servers instead
of Docker, set `CAREERGRAPH_URL=http://127.0.0.1:5173`. A failing test saves a
screenshot to `e2e-artifacts/`.

## Continuous integration and deployment (CI/CD)

Two workflows in `.github/workflows/`:

| Workflow | When | What |
|---|---|---|
| [`ci.yml`](.github/workflows/ci.yml) | every pull request, every push to a branch other than `main`, manually | checks only; no credentials, no model calls, nothing published |
| [`cd.yml`](.github/workflows/cd.yml) | every push (merge) to `main`, manually | runs `ci.yml` on the merged code, then builds, pushes and deploys |

**`ci.yml`** has three parallel jobs:

1. **Lint**: ruff, then `npm ci` and ESLint.
2. **Unit tests per container**: starts pgvector, installs locked dependencies,
   and runs one step per container image (api, resume-extractor, jd-parser,
   matcher, recommender, frontend, job-pipeline, line-classifier-train,
   line-classifier-serve) plus the skill-factor model, so a red step names the
   service that broke. Every step runs even if an earlier one fails. It then
   writes the coverage table to the run summary, uploads `coverage.xml` and
   `htmlcov/` as the `coverage-report` artifact, **fails below 70%**, and
   compiles the Vertex AI pipeline definitions.
3. **Docker build + API integration + browser tests**: builds all images,
   starts the app with `CAREERGRAPH_OFFLINE=1`, runs the HTTP integration tests
   (`tests/integration/`) against the exposed API at `http://127.0.0.1:8000` and
   through the frontend proxy, then the Playwright tests against
   `http://127.0.0.1:8080`; uploads screenshots if a browser test fails.

**`cd.yml`** (merge to `main`):

1. `ci` — the whole `ci.yml` above, on the merged commit. Nothing is built if it fails.
2. `build-push` — builds the `api` and `frontend` images, tags them with the
   commit SHA (so every deployed version maps to one commit), logs in to Google
   Cloud with GitHub OIDC (no stored key) and pushes to Artifact Registry.
3. `deploy` — gets GKE credentials, `kubectl set image` on the `api` and
   `frontend` Deployments, waits for `rollout status` (undoes the rollout if the
   new pods do not become ready), then runs the integration tests against the
   public URL in read-only mode (`CAREERGRAPH_SMOKE=1`: no run is started, so no
   model cost). Skipped until the repository variable `GKE_CLUSTER` is set.

Deploys run one at a time and are never cancelled halfway. One-time Google Cloud
setup (Artifact Registry repository, deployer service account, GitHub OIDC
trust limited to `main` of this repository): `bash scripts/setup_cicd_gcp.sh
<PROJECT_ID>`, then add the repository variables it prints. `main` is protected:
changes arrive by pull request, and the `ci.yml` checks must pass before merging.

The separate `.github/workflows/preprocess.yml` publishes preprocessing images
and pipeline specs on `ms4-jasper`. Its tests retain the Workday and lifecycle
coverage; the general CI above remains offline and does not publish resources.

The lifecycle suite covers closure confirmation, failed-source text retention,
old-run migration, complete queues for missing jobs, quality-gate pointer
behavior, and current-title eligibility. Its six observed title-change cases
also verify that the ledger retains history while excluded titles stay out of
the parsing queue and can return when their title becomes eligible again.
