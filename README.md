# CareerGraph

Upload a resume, choose job roles and levels, and get up to eight job cards:
**Apply**, **Reframe**, **Build**, or **Needs review**. Each card explains its
action. Two more tabs show a plan across the jobs, and your resume line by line
with the jobs whose requirements each line is cited for.

Harvard AC215 · Milestone 5 · jobs are refreshed daily from real postings.

**Try it: https://8-232-64-172.sslip.io** (running on Google Kubernetes Engine; click **Use a sample resume**
to see a full result without uploading anything).

![CareerGraph results page](docs/images/ui-4-results.png)

---

## Prerequisites

| To do | You need |
|---|---|
| Use the app | A browser and the link above |
| Run it on your laptop (section 1, offline demo) | [Docker Desktop](https://docs.docker.com/desktop/) |
| Run it locally with live models (section 2) | Docker, the `gcloud` CLI, your own Google Cloud project with Vertex AI and `gpt-oss-120b` enabled |
| Deploy it to Kubernetes (section 4) | Owner on a Google Cloud project with billing; the `gcloud` CLI, `kubectl`, Pulumi. [Cloud Shell](https://shell.cloud.google.com) has all of these except Pulumi, which installs with one command |
| Run the tests | [uv](https://docs.astral.sh/uv/), Node.js 20+ |

## 1. Quick start (no setup)

Needs only [Docker Desktop](https://docs.docker.com/desktop/), running.

```sh
git clone https://github.com/ShuC802/AC215_CareerGraph.git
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
   then up to eight checked job cards on the **Jobs** tab. When matching is
   complete, the **Plan** tab can be opened: skills to show on your resume and
   gaps to close, across the jobs within reach. Where a plan item is a whole
   requirement sentence of a posting, the plan also says which job's action
   would change if your resume fully showed it (for example Build → Apply).
   The **Your resume** tab also opens then. It lists each line of your resume
   with the number of checked jobs where the matcher cites that line as
   evidence that you meet a requirement, one square per job. The most-cited
   line is named above the tabs.
4. Long parts start closed; click to open them: the notes on a card, its
   related skills, and the job names under each plan item.
5. Read each card: its action, the notes that cite your resume lines, and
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

## 4. Deployment (Kubernetes) and CI/CD

The public site runs on a GKE Autopilot cluster created by Pulumi code in
[`deploy/`](deploy/README.md): an Ingress with a Google-managed HTTPS
certificate on a static IP, frontend pods behind it, an internal API Service, and
API pods that share one Cloud Storage bucket for run status and results, so any
pod can answer any request. Pods reach
Vertex AI and the job data through Workload Identity; there is no key file.

| What | How |
|---|---|
| First deployment | [deploy/README.md](deploy/README.md): a one-time setup script, then `pulumi up` |
| Every later change | Merge a pull request into `main`. `.github/workflows/cd.yml` runs all tests, builds and pushes the images (tagged with the commit SHA), rolls them out, and tests the public URL. A failed rollout is undone |
| Pull requests | `.github/workflows/ci.yml`: lint, unit tests for every container with a coverage gate, HTTP integration tests against the running API, browser tests. Details: [TESTING.md](TESTING.md) |
| Scale by hand | `kubectl -n careergraph scale deployment/api --replicas=3` ([demo steps](deploy/README.md#manual-scaling-the-ms5-demo)) |
| ML workflow (skill model) | The model behind the "Related skills" line is retrained and checked automatically: in CI on every code or data change, and in the API on every new job release. It is scored the way the app uses it, and served only when it ranks better than a frequency baseline (Recall@3, 95% interval) and its probabilities are not worse (log loss). Steps, thresholds and report: [skill model README](src/skill-factor/README.md#ml-workflow-retrain-evaluate-gate-deploy) |
| Remove everything | `pulumi destroy` in `deploy/` |

## Known issues

- **Hostname.** The HTTPS address uses the free sslip.io service, which turns
  the IP into a name (`8-232-64-172.sslip.io`). If that service were down, the
  name would not resolve; a bought domain can replace it (see
  [deploy/README.md](deploy/README.md#https-address)).
- **Uploaded resumes** are sent over HTTPS, kept for 7 days in a private
  bucket for the run, then deleted. There are no user accounts, so a resume is
  not saved between visits.
- **Job data quality.** Some extracted requirements are company boilerplate or
  fragments (for example "About Expedia Group" or a bare salary number). They
  come from the requirement parser in the daily pipeline (v6 since MS5), which
  decides which posting lines are requirements; the API no longer filters them
  a second time.
- **Experience level** is often not stated in a posting; such jobs are listed as
  entry level, and the card says so.
- **Location** is free text; non-US postings get a warning on the card rather
  than being filtered out.
- On Kubernetes the page shows the shortlist and then the final cards, without
  the card-by-card progress seen locally. A pod that is replaced while a run
  is in progress gets 5 minutes to finish it.
- The public site is meant for the course and will be shut down after grading,
  to stop billing.

## 5. Documentation

| Topic | Where |
|---|---|
| Design: UI flow, architecture, data flow, sequence, API, code layout | [docs/DESIGN.md](docs/DESIGN.md) |
| Tests, coverage, CI/CD, and how to run them | [TESTING.md](TESTING.md) |
| Deployment to Kubernetes (GKE + Pulumi), scaling | [deploy/README.md](deploy/README.md) |
| Job data the app reads (release format) | [RELEASE_CONTRACT.md](src/api-service/RELEASE_CONTRACT.md) |
| Daily job pipeline | [cloud/README.md](cloud/README.md), [PARSING.md](src/job-pipeline/PARSING.md) |
| Skill model: method, evaluation, validation gate (metrics and thresholds) | [src/skill-factor/README.md](src/skill-factor/README.md) |
| Line classifier: training and serving (MS3) | [training](cloud/line_classifier_train/README.md), [serving](cloud/line_classifier_serve/README.md) |
| **MS4 submission index** (every requirement → file and evidence) | [deliverables/MS4](deliverables/MS4/README.md) |
| Earlier milestones | [MS3 deliverables](deliverables/README.md), [MS3 README](deliverables/MS3-README.md), [MS2 deliverables](deliverables/MS2-deliverables/README.md) |

## 6. Tests

```sh
uvx ruff@0.15.2 check .                                   # Python lint
uv sync --locked --project src/api-service --group dev
uv run --no-sync --project src/api-service python -m pytest -q src/api-service/tests
```

Every pull request runs lint, unit tests for every container with a 75% coverage
minimum, the skill model's validation gate, HTTP integration tests against the
running API, and browser tests in GitHub Actions. Every merge to `main` runs the same checks, then builds the
images and deploys them. Commands and details: [TESTING.md](TESTING.md).
