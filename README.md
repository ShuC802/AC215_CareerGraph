# CareerGraph

Upload a resume, choose job roles and levels, and get up to eight job cards:
**Apply**, **Reframe**, **Build**, or **Needs review**. Each card shows the job's
requirements and the resume lines that meet them.

Harvard AC215 · Milestone 4 · jobs are refreshed daily from real postings.

![CareerGraph results page](docs/images/ui-4-results.png)

---

## 1. Quick start (no setup)

Needs only [Docker Desktop](https://docs.docker.com/desktop/), running.

```sh
git clone --branch milestone4 https://github.com/ShuC802/AC215_CareerGraph.git
cd AC215_CareerGraph
docker compose up -d --build
```

| Open | Address |
|---|---|
| App | http://localhost:8080 |
| API (health check) | http://localhost:8000/health |
| API docs (try every endpoint) | http://localhost:8000/docs |

Stop with `docker compose down`.

> Without Google Cloud credentials the app runs in **offline demo mode**: it uses
> a synthetic sample resume and the 239 jobs stored in this repository, and
> calls no AI model. A banner on the page says so. For real results, see section 2.
> If you already created a `.env` in section 2, start with the section 2 command instead.

### Using the app

1. Choose a PDF or DOCX resume (up to 10 MB). In offline demo mode the file
   input is disabled, so click **Use a sample resume**.
2. Click **Continue**, then select at least one role and one level.
3. Click **View matches**. The page shows the current stage, then early cards,
   then up to eight checked job cards. When matching is complete, a plan
   across jobs appears above the cards.
4. Read each card: its action, the notes that cite your resume lines, and
   **View original job**.

| Action | Meaning |
|---|---|
| **Apply** | No eligibility condition is failed, and every required technical qualification is shown |
| **Reframe** | A required technical qualification is only partly shown; follow the note (add a bullet that uses the skill, or add scope and results to the cited bullet) |
| **Build** | A required technical qualification is not shown in the resume |
| **Needs review** | An eligibility condition is not met, or a requirement could not be checked; read the original posting |

The first matching rule wins, in this order: an eligibility condition is not met
(Needs review); a required technical qualification is missing (Build); one could
not be checked (Needs review); one is partly shown (Reframe); otherwise Apply. A
posting with no checkable required qualification, or with a nationality or
citizenship restriction in its title, is also Needs review. Exact rules:
[matcher README](src/matcher/README.md#recommended-action).

## 2. Run with live models and today's jobs

Uses **your own** Google Cloud project: billing, the Vertex AI API, and the
`gpt-oss-120b` model in Model Garden enabled. Never use a teammate's project.
Reading the daily job data also needs read access to
`gs://ms3-run-513900-careergraph/careergraph-v6` (ask the team).

**Once** (PowerShell; replace `YOUR_PROJECT_ID`, which `gcloud projects list` shows;
this writes a new `.env`):

```powershell
gcloud auth application-default login
gcloud auth application-default set-quota-project YOUR_PROJECT_ID
@"
GCP_PROJECT_ID=YOUR_PROJECT_ID
CAREERGRAPH_DATA_STORE=gs://ms3-run-513900-careergraph/careergraph-v6
GOOGLE_APPLICATION_CREDENTIALS_FILE=$env:APPDATA\gcloud\application_default_credentials.json
"@ | Set-Content .env
```

<details><summary>macOS / Linux</summary>

```sh
gcloud auth application-default login
gcloud auth application-default set-quota-project YOUR_PROJECT_ID
cat > .env <<EOF
GCP_PROJECT_ID=YOUR_PROJECT_ID
CAREERGRAPH_DATA_STORE=gs://ms3-run-513900-careergraph/careergraph-v6
GOOGLE_APPLICATION_CREDENTIALS_FILE=$HOME/.config/gcloud/application_default_credentials.json
EOF
```
</details>

**Every time:**

```sh
docker compose -f compose.yaml -f compose.local.yaml up -d --build
```

Check it worked: http://localhost:8000/health should say `"mode":"online"`, and
http://localhost:8000/catalog shows today's job release and its job count.

Then open http://localhost:8080. A full match takes a few minutes; progress
and early job cards appear while it runs.

> **Notes**
> * `.env` and your credentials never leave your machine: both are excluded
>   from Git and Docker images, and the credentials file is mounted read-only.
> * An older `.env` may set `OPENAI_MODEL=openai/gpt-oss-20b-maas`. Delete
>   that line (the default is `gpt-oss-120b-maas`), or matching fails with a 404.
> * Leave out `CAREERGRAPH_DATA_STORE` to use the 239 jobs in the repository
>   with the live models.
> * Logs: `docker compose -f compose.yaml -f compose.local.yaml logs --tail=100 api`

## 3. What's in the repository

| Folder | What it does |
|---|---|
| `src/frontend-app` | Web app: three pages (resume, preferences, matches) served by nginx |
| `src/api-service` | FastAPI: receives requests, runs the steps below, returns results |
| `src/resume-extractor` | Reads a PDF/DOCX resume into a structured profile (LLM) |
| `src/retrieval` | Shortlists jobs by role, level and similarity |
| `src/matcher` | Checks each job requirement against the resume (rules, then LLM) |
| `src/recommender` | Turns the checks into an action and short notes per job |
| `src/skill-factor` | Experimental "Related skills" line: skills that often appear with the ones a posting lists |
| `src/job-pipeline`, `cloud/` | Daily Google Cloud pipeline that prepares the job data |
| `src/jd-parser`, `src/line-classifier` | Finds the requirements in a job posting (rules + MS3 classifier) |
| `schemas/`, `shared/` | Data formats and helpers used by every step |
| `tests/e2e` | Browser tests |
| `docs/` | Design document, diagrams, API spec |

Which parts run in the two app containers and which run in Google Cloud:
[where each part runs](deliverables/MS4/README.md#where-each-earlier-milestone-part-runs).

## 4. Documentation

| Topic | Where |
|---|---|
| Design: UI flow, architecture, data flow, sequence, API, code layout | [docs/DESIGN.md](docs/DESIGN.md) |
| Tests, coverage, CI, and how to run them | [TESTING.md](TESTING.md) |
| Deployment to Kubernetes (GKE + Pulumi), scaling | [deploy/README.md](deploy/README.md) |
| Job data the app reads (release format) | [RELEASE_CONTRACT.md](src/api-service/RELEASE_CONTRACT.md) |
| Daily job pipeline | [cloud/README.md](cloud/README.md), [PARSING.md](src/job-pipeline/PARSING.md) |
| Line classifier: training and serving (MS3) | [training](cloud/line_classifier_train/README.md), [serving](cloud/line_classifier_serve/README.md) |
| **MS4 submission index** (every requirement → file and evidence) | [deliverables/MS4](deliverables/MS4/README.md) |
| Earlier milestones | [MS3 deliverables](deliverables/README.md), [MS3 README](deliverables/MS3-README.md), [MS2 deliverables](deliverables/MS2-deliverables/README.md) |

## 5. Tests

```sh
uvx ruff@0.15.2 check .                                   # Python lint
uv sync --locked --project src/api-service --group dev
uv run --no-sync --project src/api-service python -m pytest -q src/api-service/tests
```

Every pull request runs lint, unit tests for every container with a 70% coverage
minimum, HTTP integration tests against the running API, and browser tests in
GitHub Actions. Every merge to `main` runs the same checks, then builds the
images and deploys them. Commands and details: [TESTING.md](TESTING.md).
