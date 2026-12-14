# API service

Local FastAPI gateway for the React demo. It accepts one PDF/DOCX plus independent, repeated `role_families` and `levels` fields; `sample_resume=true` selects one checked-in synthetic TXT fixture instead of an upload.

`POST /runs` returns a run ID immediately. The single background worker executes resume extraction, embedding/BM25 retrieval, detailed matching on only shortlisted jobs, and the existing deterministic recommendation report. `GET /runs/{id}` exposes stage and status; `GET /runs/{id}/result` exposes the first eight report jobs as display cards. Internal source files, reports, matches, and stage logs are saved under ignored `runtime/runs/{id}/`.

A complete or partial result also carries `resume`, for the "Your resume" tab: the resume's bullets (`lines`), every checked job in card order (`jobs`, not cut to eight), and each supported requirement with the bullets the matcher cited for it (`cites`); `null` for a report without these lists ([recommender README](../recommender/README.md)). Like the card notes, it holds text copied from the resume.

A complete or partial result also carries `skill_model`: the validation scores of the model behind the related-skills lines (`postings`, `recall_at_3`, `baseline_recall_at_3`), or `null` when no model is served because it did not pass its validation gate ([skill model README](../skill-factor/README.md#ml-workflow-retrain-evaluate-gate-deploy)). In the plan, a job entry of a capability item has `action` and `if_closed` when fully showing that item on the resume would change the job's action ([recommender README](../recommender/README.md)).

Each display card also carries `related_skills` (experimental): the known skills the posting lists and the three skills that most often appear with them, or `null` when the posting lists no known skill, or no model is served for its job catalog (the model failed its validation gate, or the catalog is too small to check). The model is fitted on the postings of the catalog the cards come from (the repository baseline, or the release when `CAREERGRAPH_DATA_STORE` is set). `POST /experimental/skill-predictions` gives the same ranking for any list of skills, and `GET` on that address lists the skills the model knows. See the [skill co-occurrence README](../skill-factor/README.md#in-the-app).

## Practice

Job cards preview up to six notes. Plan and Your resume use both `notes` and `additional_notes`, including their supporting quotes. A plan item can include `practice_topics` when there are alternative skills or the menu uses a different spelling. Each entry matches one menu option.

`GET /runs/{run_id}/result` returns `practice_skills` for the overview and for each displayed job. The overview includes named skills from the full plan and skills listed across all checked postings, including jobs beyond the displayed cards. A selected job uses its own plan skills or, if there are none, up to five skills listed in that posting. A practice option alone does not imply a skill gap.

`POST /runs/{run_id}/practice` accepts `mode`, `topic`, an optional `job_id`, `history` and an optional `finish` flag.

* For guided practice, use `learn` and a skill from the overview. When you send a `job_id`, choose a skill from that job’s `practice_skills`. The tutor explains one step at a time. The learner can ask questions, request a hint or ask for a worked example.
* For a mock interview, use `interview` with the selected job’s exact title as `topic` and its `job_id`. Older clients may omit the ID only when the title identifies a single job. The interviewer asks follow-up questions and saves feedback for the end.

Start with an empty history. Each response includes `question`, `feedback` and `offline`. For the next turn, pair the previous `question` and `feedback` with the user's `answer`. Send the ten most recent pairs in chronological order. The conversation can continue for any number of turns. After at least one reply, send `finish: true` to request a recap. The response then has an empty `question`, a summary in `feedback` and an optional `exercise`.

The browser holds the conversation. The API sends the topic and recent turns to the model. For a selected job it also sends the role title and up to five skills listed in the posting. It does not attach resume text or match notes, cache practice replies or change the report. Practice uses the existing model settings with a 20-second timeout and no automatic retries. Offline mode rotates through preset examples and cannot assess answers.

## Run locally
From the repository root:

```powershell
uv run --project src/api-service uvicorn app:app --app-dir src/api-service --host 127.0.0.1 --port 8000
```

Run the offline API and retrieval tests from the repository root (PowerShell or macOS terminal):

```sh
uv run --project src/api-service --group dev pytest -q src/api-service/tests
```

These tests use synthetic fixtures and mocked model calls. They check request validation, run status and results, stage ordering, preference filtering, retrieval ranking, and stale-vector rejection. They do not call GCP or read uploaded resumes.

Vertex calls use the repository `.env` and Google Application Default Credentials. `GCP_PROJECT_ID` is used for the embedding endpoint; if absent, it is taken from the project in `OPENAI_BASE_URL`. PDF OCR also needs the local Tesseract executable. The current service is a single-process demo, not a multi-worker production queue. Do not commit real uploaded resumes from `runtime/`.
