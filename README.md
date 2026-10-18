# CareerGraph integrated baseline

This branch combines the team's resume extractor, matcher, and recommender with the JD parser and a fixed 239-job snapshot. The matcher judgment logic is unchanged; the recommender now treats missing required requirements as unassessable. A local React frontend and FastAPI gateway connect the upload-to-recommendation flow.

## Data flow

```text
one PDF/DOCX/TXT resume -> src/resume-extractor -> ResumeProfile
role families + levels ------------------------------> hard filter
data/jobs/job.json -> offline JD parsing -> data/processed/jd_requirements.jsonl
ResumeProfile + selected parsed JDs -> src/matcher -> src/recommender
```

The interactive path adds `src/retrieval/` between the preference filter and matcher. It embeds a new resume, compares it against saved job vectors, reranks each selected role family's top candidates with BM25, then sends only those candidates to the detailed matcher. The offline JD parse and job-vector preparation do not run on each upload.

`schemas/models.py` defines the shared contracts. Preferences are a separate request input. Resume and JD extraction retain raw text and evidence; `data/aliases.json` is consulted only during matching. The two original alias candidates are retained in `data/alias-candidates/`.

## Data handoff

- `data/jobs/job.json`: 239 original job records, snapshot `snap_2026-10-14`.
- `data/processed/jd_requirements.jsonl`: one parsed `JDRequirements` object per job, in the same source order. Parser version: `jd-parser-v0.7.9-heading-coverage`; model: `openai/gpt-oss-120b-maas` on Vertex AI.
- `data/processed/careergraph.sqlite`: a portable SQLite snapshot containing the same 239 jobs and only the 239 final `v0.7.9` parses. No intermediate parser versions or trace tables are included.
- `data/processed/job_embeddings.jsonl`: 239 saved `gemini-embedding-001` job vectors from the October 18 retrieval experiment, with snapshot IDs and source-text hashes. `src/retrieval/retrieve.py prepare` refreshes only changed records after a JD update.
- `data/processed/README.md`: provenance, validation scope, and downstream cautions.

Join the files on `job_id` and require equal `snapshot_id`. Keep raw `description_text` and each `source_quote` available for retrieval and review. A future candidate-retrieval stage can run after preference filtering and before detailed matching; it should return job IDs rather than replacing requirement-level judgments.

The final parse produced 239 structurally valid outputs and 3,282 requirement records. Structural checks cover schema, unique IDs, and verbatim JD quotes. They do not establish semantic accuracy. The local experiment archive contains the detailed routing traces and review queue; those are not part of this branch.

## Code layout

- `src/jd-parser/`: offline JD extraction, clause routing, and evaluation runner.
- `src/resume-extractor/`: file reading, PDF OCR fallback, and raw resume extraction.
- `src/matcher/`: existing rules, matching-time aliases, and capability judge.
- `src/recommender/`: existing deterministic recommendation report.
- `src/retrieval/`: cached job vectors, per-resume embedding, exact cosine retrieval, and BM25 reciprocal-rank reranking.
- `src/api-service/`: FastAPI upload, background run status, and report-to-card adapter.
- `src/frontend-app/`: the original two-step React demo plus an English matches page.
- `shared/`: model client and SQLite snapshot/parse store.
- `schemas/`: common Pydantic contracts and examples.

Each Python component has its own `pyproject.toml`. Copy `.env.example` to an untracked `.env` and use Google Application Default Credentials for Vertex calls. The current `run_pipeline.py` is a legacy CLI that parses a JD again; use the API path for the fixed snapshot. The local experiment archive contains the full-match baseline and retrieval comparisons. The connected API flow has also been run with one uploaded PDF resume.

## Local interactive flow

In one terminal, from the repo root:

```powershell
uv run --project src/api-service uvicorn app:app --app-dir src/api-service --host 127.0.0.1 --port 8000
```

In another terminal:

```powershell
cd src/frontend-app
npm start
```

Open `http://127.0.0.1:5173`. The existing sample-resume control selects a local synthetic fixture; uploaded users may provide one PDF or DOCX up to 10 MiB. Choose one or more role families and levels. `POST /runs` creates a background run or reuses an exact completed local run. After retrieval, `GET /runs/{id}/result` first shows up to eight clearly labeled preliminary candidates, then updates with finished per-job matches, and finally shows the full recommendation ranking. A saved result is labeled and can be rerun fresh from the UI. A job with no assessable required requirements is marked Needs review with no coverage percentage; explicit nationality restrictions and recognized non-US locations are flagged. Internal `report.json`, per-job matches, retrieval trace, and logs remain in ignored `runtime/runs/{id}/`.

The demo uses one backend process with one queued run worker. A new resume still requires detailed model matching, which took about ten minutes for a 20-job example; preliminary candidates appeared after retrieval, about ten seconds in that run. Reusing the exact resume and preferences displays a saved result without rerunning the models. This local replay is for the demo, not a speedup for first-time users. No vector database is required for the fixed 239-job corpus.

## Docker Compose and GCP VM

For a clean checkout on Windows, follow
[`docs/LOCAL_COMPOSE_QUICKSTART.md`](docs/LOCAL_COMPOSE_QUICKSTART.md).
The single-VM Compose deployment, local Docker Desktop override, credential
handling, and proposed GCP VM rollout are documented in
[`docs/COMPOSE_GCP_VM.md`](docs/COMPOSE_GCP_VM.md). The Compose frontend listens
on VM loopback port 8080, with the API reachable only inside the Compose network.
