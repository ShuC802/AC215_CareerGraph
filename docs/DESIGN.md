# CareerGraph application design (Milestone 4)

CareerGraph helps early-career data candidates decide which jobs to apply to.
A user uploads a resume and chooses role families and levels; the app returns
up to eight job cards. Each card says **Apply**, **Reframe**, **Build**, or
**Needs review**, and explains the decision requirement by requirement, quoting
the job posting and pointing to the resume lines used as evidence.

This document covers the user interface, the solution and technical
architecture, how data moves through the system, one runtime sequence, the API
contract, and the code organization. Testing is described in
[TESTING.md](../TESTING.md); the job-catalog interface between the cloud
pipeline and the app is in [RELEASE_CONTRACT.md](../src/api-service/RELEASE_CONTRACT.md).

Contents:
[1 User interface](#1-user-interface) ·
[2 Solution architecture](#2-solution-architecture) ·
[3 Technical architecture](#3-technical-architecture) ·
[4 Data flow](#4-data-flow) ·
[5 Sequence diagram](#5-sequence-diagram) ·
[6 API contract](#6-api-contract) ·
[7 Code organization](#7-code-organization) ·
[8 Status and limitations](#8-status-and-limitations)

---

## 1. User interface

### Wireframe (MS2)

The interaction was designed in MS2 as three steps: resume, preferences, matches.

![MS2 application wireframe](../deliverables/MS2-deliverables/ms2-presentation/ui-wireframe.svg)

### Primary user flow (current app)

| Step | Screen | What the user does | What the app does |
|---|---|---|---|
| 1 | Upload your resume | Chooses a PDF/DOCX (≤ 10 MB) or the synthetic sample resume | Checks file type and size in the browser; **Continue** stays disabled until a resume is chosen |
| 2 | Choose your preferences | Selects one or more role families (DA, DS, MLE, DE) and levels (internship, campus hire, new grad) | **View matches** stays disabled until at least one role and one level are chosen |
| 3 | Matches | Waits, then reads job cards and opens the original posting | Shows the current stage, then retrieved candidates, then checked job cards as they finish (progressive results). When matching is complete, the **Plan** tab can be opened: it holds a **plan across jobs**; the cards stay on the **Jobs** tab, which stays selected. Long parts (card notes, related skills, job names under a plan item) start closed |

| 1. Resume | 2. Preferences |
|---|---|
| ![Resume step](images/ui-1-resume.png) | ![Preferences step](images/ui-2-preferences.png) |

| 3a. Loading (stage indicator) | 3b. Results |
|---|---|
| ![Loading state](images/ui-3-loading.png) | ![Results](images/ui-4-results.png) |

| 3c. Plan across jobs, above the first card (matching complete) |
|---|
| ![Plan across jobs](images/ui-6-plan.png) |

### Usability states

| State | How it is shown |
|---|---|
| Loading | A status box names the running stage (*Reading your resume*, *Finding relevant jobs*, *Checking job requirements*, *Preparing recommendations*). Retrieved candidates appear as unverified cards before detailed matching ends. |
| Empty | *No jobs match these role and experience selections.* |
| Error | Invalid files, API errors, and failed runs show an inline alert (`role="alert"`). If the API is down, the first screen says so (below). |
| Offline demo | A banner explains that no cloud credentials are configured: only the sample resume can be used, ranking is keyword-only, and requirements that need the LLM judge are marked as not checked. |
| Plan across jobs | Shown on the Plan tab when matching is complete. It lists up to five skills that are only in the resume's skills section (*Show what you already have*) and up to five skills or capabilities the resume does not show (*Learn or get experience*), each with the jobs that ask for it. Most requirements are stored as free text, so when the LLM does not find such a line supported, the skill names are read from its text with the alias table. Items with equal counts show named skills before requirement sentences. It counts only jobs within reach: the eligibility conditions do not rule the user out and required coverage is at least 50% (a met requirement counts 1, a partly met one 0.5; soft skills are not counted). A job that the API moved to *Needs review* (the posting has no required requirement that counts toward coverage, or the title states a nationality or citizenship restriction) is left out. If no job is within reach, the panel says so. Where an item is a capability line (a whole requirement sentence of the posting, not a named skill), the plan also says which jobs would get another action if the resume fully showed it: the recommender applies the matcher's action rule again with that requirement counted as supported. It is a what-if under the app's own rules, not a prediction. |
| Your resume, line by line | Shown on the Your resume tab when matching is complete. Each bullet of the resume has one square per checked job, filled when the matcher cites that bullet as evidence for a requirement it marked as supported; soft-skill requirements are not counted. The most-cited line comes first and is also named above the tabs. Under a line, closed until opened: the requirements, each with the other lines cited together with it. The citations are the LLM judge's reading; the code checks only that the cited ids exist. In offline mode the judge is not called, so the tab says that no line could be checked. |
| Job catalog | The footer shows which job catalog is in use (repository baseline or a published release) and how many jobs it has. |

![API unreachable](images/ui-5-api-unreachable.png)

The layout is a single centered column that works on desktop browsers and
narrows for phones (mobile styles in `styles.css`).

---

## 2. Solution architecture

CareerGraph has two halves that meet at a **job-catalog release**:

* **Job side (batch, Google Cloud).** Every day, new postings are cleaned,
  their requirements are extracted with the MS2 rules plus the MS3 line
  classifier, embedded, and published as an immutable release in Cloud Storage.
* **Resume side (per request, Docker Compose).** The app reads one release,
  extracts the user's resume, shortlists jobs, checks each requirement against
  the resume, and turns the results into recommendations.

![Solution architecture](images/architecture.svg)

How to read it: band **A** is everything the user sees. Every click there becomes
an HTTP request to the **frontend** container in band **B**, which forwards
`/api/*` to the **api** container. The API runs the four numbered stages; stages
1–3 call the models in band **C** live, and stages 2–3 read jobs from the
current **job catalog release**. That release is prepared separately, every day,
by the **daily job pipeline**, before any user arrives. Without Google Cloud
credentials (footnote), the app uses the job catalog stored in the repository
and makes no model calls.

| Component | Responsibility |
|---|---|
| **frontend** | Three-step UI; polls the API; never talks to a model directly. |
| **api** | Validates requests, pins the job catalog, runs the resume pipeline in a background worker, stores per-run files, serves progressive results. |
| **resume-extractor** | Reads PDF/DOCX text, asks the LLM for a structured `ResumeProfile` whose every item points to a resume line. |
| **retrieval** | Filters jobs by role and level, ranks each role's pool by embedding similarity and re-ranks with BM25 (reciprocal rank fusion); keeps 30% of the pool, at most 20 per role. |
| **matcher** | Checks each job requirement: aliases and rules first, the LLM judge only for requirements rules cannot decide; eligibility conditions are checked separately. |
| **recommender** | Computes required coverage and the action (Apply / Reframe / Build / Needs review) and writes short notes citing requirement and resume lines. |
| **skill-factor** (experimental) | "Related skills" line: skills that often co-occur with the ones a posting lists. |
| **daily job pipeline** (Vertex AI Pipelines) | Validates the Tracker export, de-duplicates and screens titles, refreshes JD text from the official ATS, parses requirements, and, as its last step, publishes a release: keeps entry-level jobs, embeds them, writes the release files and moves `live/current.json`. |
| **line classifier** (Cloud Run) | Scores every JD line: is it an applicant requirement? Used by the parser to recover requirements the MS2 rules dropped. |

---

## 3. Technical architecture

### Technologies

| Layer | Technology | Why |
|---|---|---|
| Frontend | React 18 (UMD build, no bundler), plain CSS, served by **nginx** | Small three-screen app; no build step to break; nginx also proxies `/api` so the browser sees one origin |
| API | **FastAPI** + Uvicorn, Pydantic models | Typed request/response validation and an automatic OpenAPI spec |
| Data contracts | Pydantic schemas in `schemas/models.py` (`Job`, `JDRequirements`, `ResumeProfile`, `MatchResult`) | Every stage validates its input and output, so a broken stage fails loudly |
| LLM | `openai/gpt-oss-120b-maas` on Vertex AI Model Garden, through an OpenAI-compatible client (`shared/llm_client.py`) with caching and bounded retries | Resume extraction, JD clause review, requirement judging |
| Embeddings | Vertex AI `gemini-embedding-001`, 768 dimensions | Job–resume similarity for the shortlist |
| Lexical ranking | BM25, reciprocal rank fusion (k = 60) | Keeps exact skill words important; also the offline fallback |
| Line classifier | Fine-tuned `bge-small-en-v1.5` (MS3 Model 3: 5 epochs, lr 3e-5), trained as a Vertex AI CustomJob, tracked in Weights & Biases, served on **Cloud Run** | Finds requirement lines regardless of section headings |
| Job pipeline | **Vertex AI Pipelines** (KFP), Cloud Run Job launcher, Cloud Storage object store | Daily, restartable batch processing with immutable outputs |
| Optional RAG | PostgreSQL + **pgvector** (`compose.rag.yaml`) | Gives the matcher 1–2 relevant JD chunks as extra context |
| Packaging | **Docker Compose**: `api` and `frontend` containers, named volume | `docker compose up` starts everything; credentials are mounted read-only only when needed (`compose.local.yaml`) |
| Python tooling | **uv** with locked dependencies per component, Python 3.12 | Reproducible environments in CI and on every laptop |
| Quality | GitHub Actions, pytest + pytest-cov, Node.js test runner, Playwright, ruff, ESLint | See [TESTING.md](../TESTING.md) |

### Design patterns

* **Pipeline of independent stages.** Each resume stage is a separate script
  with a JSON input and output, run as a subprocess by the API. Stages can be
  run, tested, and evaluated on their own (`run_fixtures.py`, evaluation scripts).
* **Validated contracts between stages.** Pydantic schemas plus checks that
  every quoted requirement or resume line exists in its source text.
* **Immutable, pinned releases.** The job pipeline never edits a release; it
  publishes a new one and moves `live/current.json`. Each user request records
  the release it started with, so its results never mix two catalogs.
* **Progressive results.** The API answers `202 Accepted` immediately; the
  frontend polls and shows stage, then candidates, then checked jobs.
* **Boilerplate filter before matching.** Whole-phrase rules remove
  equal-opportunity, accommodation, pay and benefits text that the parser kept
  as requirements; tests pin real requirements that share words with them
  ("inclusive of an MS", "Workers Compensation line of business").
* **Rules first, LLM second.** Aliases and deterministic rules decide what they
  can; the LLM only judges the remainder, which keeps cost down and makes
  most decisions reproducible.
* **Offline demo mode.** Without cloud credentials the same code path runs with
  the sample resume profile, BM25-only ranking, and the matcher's `--offline`
  flag. This gives a one-command demo and credential-free CI system tests.
* **Configuration by environment.** `CAREERGRAPH_OFFLINE`,
  `CAREERGRAPH_DATA_STORE`, `CAREERGRAPH_RELEASE_ID`, `GCP_PROJECT_ID`; no
  secrets in images or the repository.

---

## 4. Data flow

![Data flow](images/dataflow.svg)

The columns are the five stages the data passes through; the rows are the two
inputs. **Jobs** (top) are processed once a day in Google Cloud and end as a
release in Cloud Storage. **A resume** (bottom) is processed on each request;
its model step reads that release to find and check jobs.

What is stored where:

| Data | Location | Lifetime |
|---|---|---|
| Tracker exports, prepared queues, parse attempts, releases | Cloud Storage (`gs://…/careergraph/`) | Immutable, versioned by run and release ID |
| Classifier score cache, parse cache, vector cache | Cloud Storage (`derived/`) | Keyed by content hashes and model/parser versions; reused across days |
| Repository baseline (239 jobs) | `data/jobs/`, `data/processed/` | Fixed; used by CI and the offline demo |
| Per-request files: resume, profile, shortlist, matches, report, status | `runtime/runs/<run_id>/` in the `runtime-data` volume | Kept until `docker compose down -v` |
| Downloaded release copies | `runtime/catalogs/<release_id>/` | Checked against the manifest's SHA-256 on every load |

---

## 5. Sequence diagram

Primary flow: a user uploads a resume and views matches (online mode).

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant F as Frontend<br/>(browser page + nginx)
    participant A as API<br/>(FastAPI)
    participant P as Background stages<br/>(read resume, shortlist,<br/>check, recommend)
    participant G as Google Cloud<br/>(job release + Vertex AI)

    rect rgb(238, 244, 251)
    Note over U,G: Phase 1 · Start a request (the API answers within a second)
    U->>F: Upload resume, pick roles and levels, click "View matches"
    F->>A: POST /runs (resume file + preferences)
    A->>G: Pin the newest job release (live/current.json)
    A->>P: Start the four stages in the background
    A-->>F: 202 Accepted + run_id
    end

    rect rgb(238, 247, 241)
    Note over U,G: Phase 2 · Two things happen at the same time (can take several minutes)
    par Work: the background stages run once, in order
        P->>G: Stage 1 · LLM turns the resume into a structured profile
        P->>G: Stage 2 · embed the resume and shortlist jobs from the release
        P->>G: Stage 3 · LLM judges the requirements rules cannot decide
        P->>P: Stage 4 · action, coverage and notes for each job
    and Waiting: the frontend keeps asking for progress
        loop every 3 seconds, until the status is "complete"
            F->>A: GET /runs/{run_id}
            A-->>F: status and current stage
            F->>A: GET /runs/{run_id}/result (from the matching stage on)
            A-->>F: candidates, then the jobs checked so far
            F-->>U: progress message and early job cards
        end
    end
    end

    rect rgb(251, 246, 234)
    Note over U,G: Phase 3 · Show results (when the status is "complete")
    F->>A: GET /runs/{run_id}/result
    A-->>F: up to 8 job cards
    F-->>U: Apply / Reframe / Build / Needs review, with evidence
    end
```

Phase 2 has two lanes because the API answers at once and the work continues in
the background: while steps 6–9 run, the frontend repeats steps 10–14 every
3 seconds, so the user sees the current stage and early job cards. Steps 6–8 are
the only calls to Google Cloud models. In offline demo mode they
are skipped: stage 1 uses the stored sample profile, stage 2 ranks by keywords,
and stage 3 marks requirements that need the LLM judge as not checked.

---

## 6. API contract

Base URL: `http://localhost:8000` (the browser app reaches the same API at
`http://localhost:8080/api` through nginx). The full OpenAPI 3 spec is generated
by FastAPI and saved in [docs/api/openapi.json](api/openapi.json); interactive
docs are at `http://localhost:8000/docs`.

| Method | Path | Request | Response |
|---|---|---|---|
| GET | `/health` | – | `200 {ok, api_version: "progressive-v1", mode: "online" \| "offline"}` |
| GET | `/catalog` | – | `200 {release_id, source, job_count, counts: {role: {level: n}}}`; `503` if the configured store cannot be read |
| POST | `/runs` | `multipart/form-data`: exactly one of `resume_file` (PDF/DOCX, ≤ 10 MB) or `sample_resume=true`; `role_families` (repeat: `DA`, `DS`, `MLE`, `DE`); `levels` (repeat: `intern`, `campus`, `new_grad`); optional `fresh=true` | `202 {run_id, status: "queued"}`, or `202 {run_id, status: "complete", reused: true}` for an identical earlier request on the repository baseline; `422 {detail}` for invalid input (or an upload in offline mode) |
| GET | `/runs/{run_id}` | – | `200 {run_id, status: queued \| running \| complete \| failed, stage, updated_at, pool_count?, candidate_count?, matched_count?, message?}`; `404` |
| GET | `/runs/{run_id}/result` | – | `200` result (below); `409` while no candidates are ready; `404` |
| GET | `/experimental/skill-predictions` | – | `200 {experimental, skills, fitted_on_sha256}`; `503` if the catalog cannot be read or is too small to fit |
| POST | `/experimental/skill-predictions` | JSON `{skills: [str], top_k?: 1–50}` | `200 {experimental, method, skills, ignored, predictions}`; `422` if no skill is known; `503` as for GET |

Result shapes by phase:

```text
phase "preliminary": {phase, pool_count, candidate_count, showing, jobs: [card]}   # retrieval only, unverified
phase "partial":     {phase, candidate_count, resume_id, recommender_version, total_matched, showing, jobs: [card], plan}
phase "complete":    {phase, resume_id, recommender_version, total_matched, showing, jobs: [card], plan}
plan: {within_reach, show_on_resume: [item], to_build: [item], more_show_on_resume, more_to_build}   # top 5 per list; item: {label, kind (to_build only), required_in, jobs: [{job_id, company, title, priority, action + if_closed (capability lines only, when fully showing the item would change the job's action)}]}
resume (complete and partial): {lines: [{id, text}], jobs: [{job_id, company, title}], cites: [{job_id, quote, priority, lines: [id]}]} | null   # every resume bullet, every checked job in card order, every supported non-soft requirement with the bullets cited for it; null when the report has no resume lines (saved before recommender v0.8, or a resume with no bullets)
skill_model (complete and partial): {postings, recall_at_3, baseline_recall_at_3} | null   # validation scores of the "Related skills" model; null when none is served

card: {job_id, rank, company, title, location, url, role_family, level,
       action: apply | reframe | build | needs_review | preliminary,
       eligibility: met | not_met | unknown | null,
       required_coverage: 0–1 | null,
       notes: [{type, text, cites}], more_notes, related_skills, quality_warning}
```

A cloud worker (`worker.py`, `POST /process/{run_id}`, called by Cloud Tasks)
runs the same pipeline for the Cloud Run deployment planned for Milestone 5.

---

## 7. Code organization

Frontend, backend, and data-science code live in separate folders. Most
components have their own `tests/` folder. Retrieval is tested in
`src/api-service/tests`. The frontend has unit tests in
`src/frontend-app/app.test.mjs` and browser tests in `tests/e2e`.
The line classifier's pipeline steps and HTTP server are tested in `cloud/`;
`src/line-classifier` itself has no tests. A Python component that runs alone
has its own `pyproject.toml` and lock file.

```text
careergraph/
├── src/
│   ├── frontend-app/        FRONTEND   React UI, unit tests, nginx config, Dockerfile, ESLint config
│   ├── api-service/         BACKEND    FastAPI app, catalog loader, cloud worker, Dockerfile, tests
│   ├── resume-extractor/    BACKEND    document reader + LLM resume extraction
│   ├── retrieval/           BACKEND    shortlist (embeddings + BM25), optional pgvector chunk store
│   ├── matcher/             BACKEND    rules, aliases, LLM judge, eligibility checks
│   ├── recommender/         BACKEND    coverage, actions, notes, report
│   ├── jd-parser/           DATA SCI   MS2 rules parser, union parser, qualification terms
│   ├── job-pipeline/        DATA SCI   daily preprocessing, classifier client, parsing, release publishing
│   ├── line-classifier/     DATA SCI   labeling, training, evaluation of the line classifier
│   └── skill-factor/        DATA SCI   co-occurrence model for related skills (experimental)
├── cloud/                   DATA SCI   Vertex pipeline definitions, classifier training and serving
├── schemas/                 SHARED     Pydantic data contracts used by every stage
├── shared/                  SHARED     LLM client, job store, skill normalizer
├── data/                    DATA       239-job baseline, aliases, demo profile, labels
├── tests/e2e/               TESTS      Playwright browser tests
├── scripts/                 SCRIPTS    local release maker, parser evaluation, MS2 start script
├── run_pipeline.py          SCRIPTS    command-line run for one resume: JD parsing, extraction, matching, report
├── docs/                    DOCS       this design document, screenshots, OpenAPI spec
├── deliverables/            DOCS       submission index and evidence for MS2, MS3 and MS4
├── compose.yaml             one-command local run (frontend + api)
├── compose.local.yaml       adds local Google credentials, read-only
├── compose.rag.yaml         adds pgvector for the RAG context
└── .github/workflows/       CI (lint, tests + coverage, Docker + browser tests), pipeline image publishing
```

---

## 8. Status and limitations

| Item | Status |
|---|---|
| One-command local run (`docker compose up -d --build`), frontend at `localhost:8080`, API at `/api` | Done; offline demo without credentials |
| Daily pipeline: preprocessing, parsing with the line classifier, release publishing | Done; a new release is published every day (848 queued postings → 309 entry-level jobs after the level-rule fix) |
| App reads the published release (`CAREERGRAPH_DATA_STORE`) | Done; tested with local releases in CI and with the cloud release |
| End-to-end online run: real resume extraction, embeddings, LLM judge, daily release | Done; screenshots in [deliverables/MS4](../deliverables/MS4/README.md#evidence) |
| Cloud Run deployment of API + worker, deploy-on-merge | Milestone 5 |

Known limitations:

* Offline results are for demonstration only: requirements that need the LLM
  judge are not checked, so cards show *Needs review* and 0% required coverage.
* Jobs without an explicit level are published as `new_grad`; the original basis
  is kept in the release's `job_levels.jsonl`, and those job cards say that the
  experience level was not confirmed.
* Employer boilerplate kept by the parser (equal-opportunity and accommodation
  notices, pay ranges, benefits; about 37% of postings, already in the MS2
  parser) is removed by a phrase filter in the API before matching
  (`src/api-service/boilerplate.py`; removals are saved per run in
  `boilerplate_removed.json`). This is a temporary safety net. The line
  classifier alone admits far less noise (19 noise lines versus 233 for the MS2
  rules on the 36 reviewed test postings), but the union parser never lets it
  veto lines the rules keep, to avoid losing requirements. Letting the classifier
  veto very low-scoring lines, after measuring the recall cost, is planned for MS5.
* Recommendation quality depends on JD parsing; postings with no extractable
  required requirements are shown as *Needs review* with a warning.

---

### Editing the diagrams

* `images/architecture.svg` and `images/dataflow.svg` are plain SVG text files.
  Every label is one `<text>` line, so wording can be changed in any text editor;
  boxes and arrows are `<rect>`, `<line>` and `<path>` elements with fixed
  coordinates. Inkscape or diagrams.net can also open them for layout changes.
* The sequence diagram is Mermaid text inside this file; GitHub renders it, and
  <https://mermaid.live> previews edits.
