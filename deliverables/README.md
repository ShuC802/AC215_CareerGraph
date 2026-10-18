# Milestone 2 evidence

This folder contains a small, reviewable record of the local CareerGraph demo. The source code and exact setup instructions remain in the repository root README and component READMEs. Private resume files, parsed profiles, per-job matching traces, and model-call logs are intentionally excluded.

## Running instance

[`running-instances.png`](running-instances.png) shows the Windows Docker Compose build finishing with the API container healthy and the frontend container started. It is evidence of local startup, not by itself evidence of a completed matching request.

## Application demonstration

[`app-flow.jpg`](app-flow.jpg) shows the current working UI: upload one PDF/DOCX resume (or choose the sample), select one or more role families and experience levels, and view match/recommendation cards. The final panel shows a saved result for the same resume and preferences. Together with the completed-run artifacts below, it demonstrates working frontend-to-backend interaction; the team can also present this flow live.

The [repository README](../README.md) lists the Windows/macOS prerequisites, each developer's GCP authentication and project setup, exact Docker Compose commands, and the application URL. The React frontend sends the request to FastAPI; the API runs resume parsing, preference filtering, retrieval, detailed matching, and recommendation. The screenshot contains the uploaded file name and some resume-derived recommendation text; review it before sharing the repository outside the course team.

## Completed local request

On October 18, 2026, Jasper ran the local Docker demo with his own resume and selected **Data Scientist (DS)** plus both **Campus hire** and **New grad / 0–2 years**. The resume itself is not included here. The run ID was `bcf651c501754b418ceb4cdc61027604`.

| Artifact | What it shows |
| --- | --- |
| [`status.json`](status.json) | Run `complete`; 89 jobs in the preference-filtered pool, 20 retrieval candidates, and 20 jobs matched. |
| [`retrieval.json`](retrieval.json) | The DS pool had 89 jobs. Resume evidence was embedded with `gemini-embedding-001`; the top 40 by vector similarity were reranked with BM25 and reciprocal rank fusion, and 20 candidate job IDs were selected for detailed matching. It includes ranking scores and a hash of the query text, but no resume text. |
| [`stage-log-excerpts.txt`](stage-log-excerpts.txt) | Selected lines from the three actual stage logs, retaining model-call timing, extraction and matching counts, and report creation while omitting resume quotations and private paths. |
| [`result-summary.json`](result-summary.json) | Sanitized final output: eight displayed job cards with job metadata and decision fields, without the resume-derived `notes`. |

The 89-job pool matches the saved job snapshot: 8 DS campus-hire jobs plus 81 DS new-grad jobs. This is a **retrieval-assisted matching** example; it is not a claim that the app currently uses a vector database or a generation-oriented RAG pipeline.

The [one-page run example](run-example.md) connects the input choices, retrieval context, detailed matching, and final display output. The original stage logs and full `result.json` were reviewed locally and remain outside Git because they contain resume-derived quotations. The files in this folder are selected/redacted evidence, not byte-for-byte copies of those private source files.

## Local experiments and tests

The team also ran local JD-parsing and retrieval/matching experiments. The 239-job parsed JD snapshot and prepared vectors are in `data/processed/`. Three synthetic-resume retrieval comparisons were run locally against full matching baselines; their detailed traces and reports stay local and are not part of this folder. Their top-10 overlap counts are preliminary diagnostics, **not measured retrieval correctness or recall**, because the baseline rankings were not independently labeled for relevance.

The API/retrieval offline pytest suite has seven passing tests covering request validation, run status and stage order, preference filtering, ranking, and stale-vector rejection. Run it from the repository root with:

```sh
uv run --project src/api-service --group dev pytest -q src/api-service/tests
```

The tests mock model calls and do not use Jasper's resume or GCP credentials. This suite and the local Docker run establish different kinds of evidence; neither should be presented as a replacement for the other.

## Where the remaining deliverable code lives

| MS2 item | Repository location |
| --- | --- |
| Exact local setup and run instructions | [Root README](../README.md), [GCP setup](../docs/GCP_SETUP.md) |
| Container definitions | [Compose](../compose.yaml), [local credential mount](../compose.local.yaml), [API Dockerfile](../src/api-service/Dockerfile), [frontend Dockerfile](../src/frontend-app/Dockerfile) |
| Locked Python environment | [API pyproject](../src/api-service/pyproject.toml) and `uv.lock`; the JavaScript frontend uses its own `package.json`/lockfile |
| Versioned job snapshot and parsed data | [Data-versioning notes](../docs/DATA_VERSIONING.md), `data/jobs/`, `data/processed/` |
| Retrieval-assisted matching | [Retrieval module](../src/retrieval/retrieve.py), [request contract](../docs/REQUEST_CONTRACT.md), [one completed request](run-example.md) |
| Working app skeleton | [App-flow screenshot](app-flow.jpg), [frontend](../src/frontend-app/), [FastAPI gateway](../src/api-service/app.py) |

The current code does not implement chunk-level vector-DB integration. JD parsing and job-vector preparation run when the saved job snapshot changes; the interactive Compose app consumes those prepared files. These are scope limitations to explain in the presentation, not completed RAG deliverables.
