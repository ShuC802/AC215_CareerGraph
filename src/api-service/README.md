# API service

Local FastAPI gateway for the React demo. It accepts one PDF/DOCX plus independent, repeated `role_families` and `levels` fields; `sample_resume=true` selects one checked-in synthetic TXT fixture instead of an upload.

`POST /runs` returns a run ID immediately. The single background worker executes resume extraction, embedding/BM25 retrieval, detailed matching on only shortlisted jobs, and the existing deterministic recommendation report. `GET /runs/{id}` exposes stage and status; `GET /runs/{id}/result` exposes the first eight report jobs as display cards. Internal source files, reports, matches, and stage logs are saved under ignored `runtime/runs/{id}/`.

Each display card also carries `related_skills` (experimental): the known skills the posting lists and the three skills that most often appear with them, or `null` when the posting lists no known skill or its job catalog is too small to fit the model. The model is fitted on the postings of the catalog the cards come from (the repository baseline, or the release when `CAREERGRAPH_DATA_STORE` is set). `POST /experimental/skill-predictions` gives the same ranking for any list of skills, and `GET` on that address lists the skills the model knows. See the [skill co-occurrence README](../skill-factor/README.md#in-the-app).

Run locally from the repository root:

```powershell
uv run --project src/api-service uvicorn app:app --app-dir src/api-service --host 127.0.0.1 --port 8000
```

Run the offline API and retrieval tests from the repository root (PowerShell or macOS terminal):

```sh
uv run --project src/api-service --group dev pytest -q src/api-service/tests
```

These tests use synthetic fixtures and mocked model calls. They check request validation, run status and results, stage ordering, preference filtering, retrieval ranking, and stale-vector rejection. They do not call GCP or read uploaded resumes.

Vertex calls use the repository `.env` and Google Application Default Credentials. `GCP_PROJECT_ID` is used for the embedding endpoint; if absent, it is taken from the project in `OPENAI_BASE_URL`. PDF OCR also needs the local Tesseract executable. The current service is a single-process demo, not a multi-worker production queue. Do not commit real uploaded resumes from `runtime/`.
