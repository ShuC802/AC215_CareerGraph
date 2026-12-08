# Milestone 2 evidence

Use the [submission checklist](SUBMISSION.md) as the entry point, the
[run guide](../docs/RUN_MS2.md) for reproduction, and the
[presentation package](ms2-presentation/README.md) for the walkthrough.

This folder contains reviewable evidence for the containerized CareerGraph app,
including its chunked retrieval workflow. Start with the
[synthetic RAG demonstration](rag-demo/README.md). Its input, retrieved context,
model outputs, logs, and data hashes are included, so the evidence can be read
without GCP credentials. The source code and exact setup instructions remain in
the [repository README](../README.md) and component READMEs.

## Current RAG evidence

The current pipeline preserves the original job-level embedding/BM25 shortlist
and adds source context from PostgreSQL with pgvector. The fixed corpus has 239
jobs and 1,038 chunks, using `gemini-embedding-001` with 768 dimensions. The
[synthetic example](rag-demo/README.md) shows a resume query, preference-filtered
shortlist, retrieved chunks, and matching output. The final snapshot contains
3,277 parsed requirements after the section-boundary correction.

The [runtime check](rag-demo/runtime-check.json) records the running containers,
database counts, final API snapshot hashes, and HTTP health response. The
[controlled example](rag-demo/controlled/README.md) also preserves the exact
prompt for one job and all three matching outputs from the post-fix evaluation.
The [parser-fix evaluation](parser-fix-evaluation.md) and
[earlier RAG evaluation](rag-evaluation.md) document quality limitations. We claim
working integration, not demonstrated accuracy improvement.

All resumes in `rag-demo/` are fictional. The older personal-resume example
below is preserved as separately dated evidence; its underlying resume and full
matching traces remain excluded.

## Archived October 18 application evidence

The files below predate chunk-level vector-database integration and the parser
refresh. They demonstrate the earlier application flow, not the current RAG
outputs.

### Running instance

[`running-instances.png`](running-instances.png) shows the Windows Docker Compose build finishing with the API container healthy and the frontend container started. It is evidence of local startup, not by itself evidence of a completed matching request.

### Application demonstration

[`app-flow.jpg`](app-flow.jpg) shows the earlier working UI: upload one PDF/DOCX resume (or choose the sample), select one or more role families and experience levels, and view match/recommendation cards. The final panel shows a saved result for the same resume and preferences. Together with the completed-run artifacts below, it demonstrates working frontend-to-backend interaction.

The [repository README](../README.md) lists the Windows/macOS prerequisites, each developer's GCP authentication and project setup, exact Docker Compose commands, and the application URL. The React frontend sends the request to FastAPI; the API runs resume parsing, preference filtering, retrieval, detailed matching, and recommendation. The screenshot contains the uploaded file name and some resume-derived recommendation text; review it before sharing the repository outside the course team.

### Completed local request

On October 18, 2026, Jasper ran the local Docker demo with his own resume and selected **Data Scientist (DS)** plus both **Campus hire** and **New grad / 0–2 years**. The resume itself is not included here. The run ID was `bcf651c501754b418ceb4cdc61027604`.

| Artifact | What it shows |
| --- | --- |
| [`status.json`](status.json) | Run `complete`; 89 jobs in the preference-filtered pool, 20 retrieval candidates, and 20 jobs matched. |
| [`retrieval.json`](retrieval.json) | The DS pool had 89 jobs. Resume evidence was embedded with `gemini-embedding-001`; the top 40 by vector similarity were reranked with BM25 and reciprocal rank fusion, and 20 candidate job IDs were selected for detailed matching. It includes ranking scores and a hash of the query text, but no resume text. |
| [`stage-log-excerpts.txt`](stage-log-excerpts.txt) | Selected lines from the three actual stage logs, retaining model-call timing, extraction and matching counts, and report creation while omitting resume quotations and private paths. |
| [`result-summary.json`](result-summary.json) | Sanitized final output: eight displayed job cards with job metadata and decision fields, without the resume-derived `notes`. |

The 89-job pool matches the saved job snapshot: 8 DS campus-hire jobs plus 81 DS new-grad jobs. This archived run used the original **retrieval-assisted matching** path. The newer pgvector example is documented separately above.

The [one-page run example](run-example.md) connects the input choices, retrieval context, detailed matching, and final display output. The original stage logs and full `result.json` were reviewed locally and remain outside Git because they contain resume-derived quotations. The files in this folder are selected/redacted evidence, not byte-for-byte copies of those private source files.

## Where the remaining deliverable code lives

| MS2 item | Repository location |
| --- | --- |
| Exact local setup and run instructions | [Root README](../README.md), [GCP setup](../docs/GCP_SETUP.md) |
| Container definitions | [Compose](../compose.yaml), [local credential mount](../compose.local.yaml), [RAG services](../compose.rag.yaml), [API Dockerfile](../src/api-service/Dockerfile), [frontend Dockerfile](../src/frontend-app/Dockerfile) |
| Locked Python environment | [API pyproject](../src/api-service/pyproject.toml) and [uv.lock](../src/api-service/uv.lock). The frontend serves committed React assets through nginx; it does not install npm dependencies or use a lockfile in its Docker build. |
| Versioned job snapshot and parsed data | [Data-versioning notes](../docs/DATA_VERSIONING.md), `data/jobs/`, `data/processed/` |
| Chunking, vector storage, and retrieval | [Chunk store](../src/retrieval/chunk_store.py), [retrieval module](../src/retrieval/retrieve.py), [synthetic query and output](rag-demo/README.md) |
| Frontend/backend request contract | [Request contract](../docs/REQUEST_CONTRACT.md), [archived completed request](run-example.md) |
| Working app skeleton | [App-flow screenshot](app-flow.jpg), [frontend](../src/frontend-app/), [FastAPI gateway](../src/api-service/app.py) |

Real-database unit tests use deterministic vectors. The separately labeled
synthetic RAG artifacts above record live Gemini embedding and live matcher
calls; the saved outputs can be inspected without repeating those calls.
