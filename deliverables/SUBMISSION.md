# CareerGraph — Milestone 2 submission

CareerGraph connects a resume to a fixed snapshot of early-career data jobs,
then explains recommendations using requirement-level resume evidence. This
submission adds original-job-description chunk retrieval in pgvector while
preserving the existing Gemini embedding and job shortlist.

## Start here

1. **Run:** [MS2 setup and one-command startup](../docs/RUN_MS2.md).
2. **Inspect a completed example:** [synthetic RAG evidence](rag-demo/README.md).
3. **Present:** [editable slides and walkthrough](ms2-presentation/README.md).
4. **Check provenance:** [data versions](../docs/DATA_VERSIONING.md) and
   [snapshot refresh manifest](../data/processed/refresh_manifest.json).
5. **Review validation:** [parser fix and controlled evaluation](parser-fix-evaluation.md).

## Criteria and evidence

The [official 2026 MS2 instructions](https://harvard-iacs.github.io/2026-AC215/milestone2/)
require a containerized workflow runnable with “one command”, basic data
versioning, an LLM retrieval example, and an app skeleton. They require submission
through the `milestone2` GitHub branch and the full commit hash on Canvas by
October 20, 2026 at 10 PM ET. Presentation and Q&A are assessed separately.

| Requirement | Evidence in this submission |
| --- | --- |
| Local environment and running instances | [Environment screenshot](running-instances.png), current [runtime/retrieval evidence](rag-demo/README.md), [setup guide](../docs/RUN_MS2.md). The older screenshot is labeled separately from current RAG evidence. |
| Containers and reproducible startup | [Startup script](../scripts/run_ms2.sh), [Compose](../compose.yaml), [credential mount](../compose.local.yaml), [pgvector overlay](../compose.rag.yaml), [API Dockerfile](../src/api-service/Dockerfile), [frontend Dockerfile](../src/frontend-app/Dockerfile). |
| Dependency management | Python API: [pyproject.toml](../src/api-service/pyproject.toml) and [uv.lock](../src/api-service/uv.lock); offline parser: [pyproject.toml](../src/jd-parser/pyproject.toml) and [uv.lock](../src/jd-parser/uv.lock). The frontend and stock PostgreSQL images are not Python environments. |
| Data/version tracking | [Container-to-data mapping](../docs/DATA_VERSIONING.md), [processed snapshot](../data/processed/README.md), [file hashes and refresh provenance](../data/processed/refresh_manifest.json). |
| Collection, chunking, vectorization, database | [Source snapshot](../data/jobs/job.json), [retrieval design](../src/retrieval/README.md), [chunk store](../src/retrieval/chunk_store.py). Fixed 239-job corpus, 1,038 original-JD chunks, Gemini 768-dimensional embeddings, pgvector cosine search. |
| Query → retrieved context, with logs/input/output | [Synthetic evidence bundle](rag-demo/README.md). Includes exact source passages, job IDs, offsets and recorded run provenance. |
| Mock-up and UI/backend interaction | [Three-screen wireframe](ms2-presentation/ui-wireframe.svg), [app-flow panels](app-flow.jpg), [working React UI](../src/frontend-app/), [FastAPI](../src/api-service/app.py), and [synthetic demo](rag-demo/README.md). Existing panels document the earlier integrated UI; the current demo adds RAG behind the same flow. |
| Validation and early experiments | [242 passing tests and snapshot checks](validation.txt), [CI](../.github/workflows/ci.yml), [initial comparison](rag-evaluation.md), [controlled parser refresh and rerun](parser-fix-evaluation.md). Integration correctness is tested separately from match quality. |

## What the team should demonstrate

Use the built-in synthetic resume and choose **Data Analyst → Internship**. Show
the preference filter and the three shortlisted jobs. With this sample all three
cards end as **Needs review** with **Eligibility: Not Met**, and each card's
only note is its blocking eligibility reason, so the UI shows no resume
evidence; the UI never displays retrieved passages. Show both in the packaged
run: the two retrieved source passages per job, with offsets, in
[run/context.json](rag-demo/run/context.json), and Astera requirement R9,
`supported` with resume evidence ED2 and P1.1, in [its match
file](rag-demo/run/matches/src_d4145d95f60178abb57b.json). If cloud access is
unavailable, walk through the saved synthetic artifacts and clearly identify
them as a recorded run.

The sample input is synthetic. Older personal-run screenshots and sanitized
artifacts are retained in [the archive index](README.md); they are not the main
RAG example. No credentials or private resume originals are included in the new
bundle.

## Scope and limitations

The app uses a fixed snapshot, one local background worker, and externally
hosted Vertex models. Startup needs the reviewer's own GCP access and can incur
embedding/model charges. Prepared chunks persist across runs. This is a local
course demo; it has no user accounts or production deployment.

The parser fix removed five false requirements across three jobs. It did not
establish a reliable overall match-quality improvement. Retrieved employer
text is context only; candidate support must come from resume evidence. The
small evaluation still shows unsupported model inferences and run variability.

## Final handoff

- Use the tested `milestone2` commit, not a moving branch name, for the Canvas hash.
  Obtain the full hash with `git rev-parse HEAD` from that checkout.
- Confirm the GitHub checks on that exact commit and the TF's repository access.
- Upload/enter the full commit hash in Canvas. Packaging the repository does not
  submit Canvas or schedule the TF meeting.
- Rehearse the [presentation and Q&A guide](ms2-presentation/README.md) together;
  every member should be able to explain all components.
