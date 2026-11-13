# Speaker, demo, and Q&A guide

Use the PPTX speaker notes for the detailed script and per-slide sources.
The outline below is designed for about 12–13 minutes including a short demo.
Assign speakers based on actual contributions. Every member should be able to
explain the full flow.

## Presentation route

| Slide | Time | Main point | Repository evidence |
| --- | --- | --- | --- |
| 1. CareerGraph | 0:40 | Resume evidence and job requirements define the product. | [Root README](../../README.md) |
| 2. Application wireframe | 1:00 | Upload or sample, preferences, retrieval, evidence-linked recommendations. | [Request contract](../../docs/REQUEST_CONTRACT.md) |
| 3. Containerized execution | 1:15 | nginx, Python API, PostgreSQL, and offline JD preparation have distinct responsibilities. | [Startup guide](../../docs/RUN_MS2.md), [API Dockerfile](../../src/api-service/Dockerfile) |
| 4. Fixed inputs and traceable versions | 1:15 | Snapshot IDs, hashes, parser provenance, and embedding metadata support repeatable runs. | [Data versioning](../../docs/DATA_VERSIONING.md), [refresh manifest](../../data/processed/refresh_manifest.json) |
| 5. RAG preserves the existing shortlist | 1:30 | Additional employer context follows the existing ranking and uses the same query vector. | [Retrieval design](../../src/retrieval/README.md) |
| 6. A complete retrieval example | 1:25 | A synthetic DA/intern query produces 3 selected jobs and 6 passages from an 8-job pool. | [RAG demo](../rag-demo/) |
| 7. The app connects the full workflow | 1:30 | Show one fresh request, read the blocking eligibility reasons, then inspect one requirement's resume evidence in the packaged match JSON. | [App source](../../src/frontend-app/app.js), [RAG demo](../rag-demo/) |
| 8. Parser section boundary repair | 1:15 | A heading boundary fix removes five false conditions from three jobs. | [Regression tests](../../src/jd-parser/tests/test_section_boundaries.py) |
| 9. Validation | 1:25 | 242 passing tests and the October 19 provisional diagnostic (earlier judge prompt) answer different questions. | [Evaluation report](../parser-fix-evaluation.md) |
| 10. Scope and next steps | 1:00 | State the current demo boundary and next work on evidence judgments. | [Root README](../../README.md), [evaluation report](../parser-fix-evaluation.md) |

## Demo rehearsal

1. Complete the GCP and Application Default Credentials (ADC) prerequisites in
   [the startup guide](../../docs/RUN_MS2.md). Start Docker Desktop. Run
   `sh scripts/run_ms2.sh` from the repository root. Keep the same Compose
   project name so the index volume is reused. Initial chunk preparation makes
   paid Vertex calls for new chunks and can take several minutes.
2. Open the URL documented for your Compose setup. The default is
   `http://127.0.0.1:8080`. The separate development demo may use port 18080.
   Do not present one port as universal.
3. Choose **Use a sample resume**, click **Continue**, select **Data Analyst**
   and **Internship**, and click **View matches**. Show preliminary results
   while detailed matching runs. With the sample, all three cards end as **Needs
   review** with **Eligibility: Not Met**. If the app replays a completed
   request, identify it as a saved result or choose **Run fresh matching** for a
   new application run; model-level caches can still be reused.
4. Show each card's single **Check: Not eligible** note. For Stripe it is the
   graduation window (December 2027 or spring/summer 2028); for Astera it is a
   current bachelor's program. This sample produces no **See more details**.
   Open the packaged [Astera
   match](../rag-demo/run/matches/src_d4145d95f60178abb57b.json) and show R9:
   its `supported` status, evidence IDs ED2 and P1.1, and the judge's reason;
   the requirement quote is R9's `source_quote` in
   [run/shortlist.jsonl](../rag-demo/run/shortlist.jsonl). Explain that valid
   references alone do not prove the model's interpretation is correct.
5. Open the packaged [RAG example](../rag-demo/) and show the query input,
   selected job IDs, and a retrieved passage with source offsets. Explain that
   this is employer text. Candidate claims must use resume evidence.
6. If cloud inference is slow or unavailable, use the saved example. Clearly
   identify its run and snapshot instead of claiming a fresh live run finished.

The current app screenshot, [rag-demo/result.png](../rag-demo/result.png), shows
fresh browser run `8a907ec47ce94af1a3c07b69e81c6155`, completed October 20 at
16:48:53 UTC (12:48 PM Boston), using the current parser snapshot. All three
matcher calls were fresh because the current judge prompt had no cached answers.
Resume parsing reused its cached extraction, and the query embedding was fresh.
Do not describe it as an uncached-model benchmark.

Do not display credential contents or personal resumes. ADC is mounted
read-only and supplies short-lived tokens. The demo uses the caller's own
authorized GCP project.

## Questions every member should rehearse

**What does the project actually recommend?**

It compares one resume against requirements in a fixed snapshot of early-career
jobs. It shows evidence-linked Apply, Reframe, Build, or Needs review guidance.
These are model-assisted interpretations, not hiring predictions or a promise
that a candidate meets every requirement.

**Where does the data come from, and how does a new snapshot enter the app?**

The immutable input is `data/jobs/job.json`, identified as `snap_2026-10-14`.
The source contains 239 jobs. Offline parsing records job ID, source hash,
parser/model provenance, requirement quotes, and priorities. Prepare and
validate the JSONL/SQLite/vector bundle together before promoting it. Update
job embeddings and prepare changed source chunks, then rebuild the API image.
See [data versioning](../../docs/DATA_VERSIONING.md).

**Why preserve the existing retrieval path?**

It already implements role/level filtering, Gemini query/document vectors,
exact cosine ranking, and BM25 with reciprocal rank fusion. The RAG addition
has a bounded purpose: supply original-JD passages after job selection without
changing the shortlist. Integration tests compare the IDs and ranking directly.

**How does the ranking work?**

For each selected role family, retain 30% of its eligible pool, capped at 20
jobs. Embedding similarity identifies a candidate set, then keyword ranking
and reciprocal rank fusion combine the rankings. The code uses exact cosine
on 768-dimensional vectors. Explain the candidate-count rounding from
[`retrieve.py`](../../src/retrieval/retrieve.py) if asked instead of guessing.

**Why pgvector, and why no approximate index?**

PostgreSQL stores chunk text together with IDs, offsets, hashes, and embedding
metadata. At 1,038 chunks, exact cosine search is adequate for the current demo
and avoids extra approximate-search configuration. This is a scope choice,
not a performance result at production scale.

**Why 1,500 characters with 200-character overlap?**

This simple windowing scheme bounds prompt context and keeps overlap at passage
boundaries. It is an initial implementation choice. The project has not shown
that these settings are optimal. Character windows can split sentences.

**How many embedding calls occur per request?**

For a fresh request with a nonempty preference-filtered pool, one resume query
embedding supports both job ranking and chunk retrieval. Replaying a saved
application result makes no new embedding call; an empty pool also needs none.
Prepared job and chunk vectors are reused. Chunk preparation embeds only
missing or changed records. See the single-query assertion in
[`test_rag_handoff.py`](../../src/api-service/tests/test_rag_handoff.py).

**Can retrieved text replace missing resume evidence?**

No. The matcher retains all parsed requirements. Retrieved JD passages can
clarify employer wording but cannot add candidate skills or introduce extra
requirements. Citation validation accepts resume evidence IDs only. The
evaluation still found semantic overclaims, so this separation is necessary
but does not solve all evidence-entailment errors.

**What happens if preparation is interrupted or data is stale?**

Chunk preparation commits complete jobs and can reuse successful work on rerun.
Changed-job replacement is atomic after new embeddings succeed. Requests reject
missing, incomplete, or stale vectors/chunks with a visible error. They do not
silently continue using an invalid index. The database tests use isolated
schemas and exercise these cases.

**What did the parser bug teach us?**

The heading “Internship experience and compensation” failed to close a
Qualifications section. The targeted fix and regressions remove five false
conditions across three jobs. The controlled refresh preserves 236 unchanged
parses and all 392 eligibility conditions. It also refreshes the three changed
job vectors. Raw descriptions are unchanged, so the chunk vectors remain valid.

**Did RAG improve matching quality?**

The current evidence does not demonstrate that. The October 19 diagnostic, run
after the parser fix with the earlier judge prompt (`judge-prompt-v0.2`,
`matcher-v0.3`), has acceptable agreement on 21/30 common rows without context
and 19/30 with context. These are provisional reference labels with only 22
distinct clauses. In that run, identical Stripe prompts disagreed on 6 of 8
statuses. In the October 20 UI run, with the current prompt and retrieved
context (so the two Stripe prompts differ by job ID), the two postings received
identical statuses; one sample does not establish stability. The diagnostic has
not been rerun on the current code. The historical benchmark is separate and
should not be pooled with these rows. Read the [evaluation
report](../parser-fix-evaluation.md).

**What do the 242 passing tests establish?**

They cover API behavior, resume extraction, parser boundaries, matching rules
including eligibility checks against parsed education, recommendation logic and
note de-duplication, real pgvector integration, and startup regressions. They
support implementation correctness under tested cases. Deterministic test
vectors and mocked LLM paths do not establish semantic quality. The live
synthetic example supplies separate evidence of model and database integration.

**How do credentials reach the containers?**

The local Compose override mounts the user's ADC file read-only. The shared
client exchanges ADC for short-lived Google access tokens used by Vertex MaaS
and the embedding API. `GCP_PROJECT_ID` chooses the authorized billing project.
No static Google service-account key or OpenAI API key belongs in the repo.

**Which data does each container use?**

The API reads the fixed raw-job JSON, parsed requirements JSONL, and saved job
vectors. PostgreSQL stores the same snapshot's source chunks. The separate JD
parser reads the raw snapshot when rebuilding prepared data. nginx serves the
application and has no direct job-data input. Resume extraction consumes the
request's uploaded resume rather than the job snapshot. SQLite is a versioned
handoff artifact, not the API's live read path.

**Why not add a Python environment to nginx or PostgreSQL?**

Python components use `pyproject.toml` and locked `uv` dependencies. nginx and
PostgreSQL are runtime images for their respective services, so they do not run
Python project code. Explain their Dockerfiles/image versions and the separation
of responsibilities when discussing the rubric's environment requirement.

**What remains beyond MS2?**

The app is a local single-worker demo with a fixed snapshot and external cloud
inference. It has no application-level accounts. The immediate quality work is
stricter support for every component of a compound requirement, team-reviewed
labels, and repeated evaluations of the current code, including the new
eligibility checks. Fresh job ingestion and production deployment are separate
extensions.

## Before the TF meeting

- Rehearse the full deck once and keep the live demo within its allotted time.
- Every member should locate a Dockerfile, data-version manifest, retrieval
  function, regression test, and source-context validation path.
- Each member should describe their actual contribution and one design tradeoff.
  This guide does not assign ownership.
- Confirm the presented deck and evidence match the commit on `milestone2`.
  Submit that full hash on Canvas by the official deadline. Do not describe
  local packaging as a completed Canvas submission.

Source for presentation, submission, and shared-understanding requirements:
[AC215 2026 Milestone 2](https://harvard-iacs.github.io/2026-AC215/milestone2/).
