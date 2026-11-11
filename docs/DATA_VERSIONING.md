# Job data snapshots and SQLite working store

The immutable input is `data/jobs/job.json`: 239 jobs from `snap_2026-10-14`.
It is not rewritten during ingestion or parsing. `out/careergraph.sqlite` is a
local, rebuildable store for querying jobs and retaining completed JD parses;
`out/` is excluded from Git.

For this branch's handoff, `data/processed/careergraph.sqlite` is a fixed copy
containing 239 jobs and one selected parse per job. The October 18 refresh
contains three corrected `jd-parser-v0.7.10-compensation-boundary` parses and
236 revalidated `jd-parser-v0.7.9-heading-coverage` parses with their original
provenance. See `data/processed/refresh_manifest.json`. It is separate from the
local working store in `out/`. Stage processing in a new local database, validate
the complete JSONL/SQLite/vector bundle, then replace the handoff files together.

From the project root, import a snapshot with:

```bash
python shared/job_store.py --input data/jobs/job.json --db out/careergraph.sqlite
```

The import validates the shared `Job` schema, unique job IDs, one snapshot ID
per file, and each `content_hash` against SHA-256 of the exact UTF-8
`description_text`. It records the snapshot ID, source-file SHA-256, job count,
and import time. Re-importing identical bytes is safe; attempting to reuse the
same snapshot ID for different bytes fails. To ingest a new batch, preserve its
source file separately and give it a new snapshot ID. The shared schema permits
an optional suffix such as `snap_2026-10-16_2` for a second batch on one date.

SQLite stores every imported job record, including metadata and original JD.
Its `jd_parses` table stores validated raw requirements and source quotes with
the job ID, snapshot ID, description hash, parser version, model, and parse time.
Changing any of description hash, parser version, or model causes a new parse.
An unchanged JD from an earlier snapshot can reuse its parse under the new
snapshot ID; changed role or level metadata is still stored as part of the new
job record. No alias normalization occurs during ingestion or extraction.

Run the JD parser with `--db out/careergraph.sqlite`. Successful jobs are
committed one at a time, so a failed batch can be rerun without paying for
already completed jobs. The JSONL output is generated in input order after
the selected batch completes. Remove or choose a new JSONL output path before
rerunning a fully completed batch: existing output files are never overwritten.

For the current MS2 data-version statement:

| Component | Job data version used |
| --- | --- |
| JD parser | `data/jobs/job.json`, `snap_2026-10-14` |
| Matcher | same job snapshot and matching `JDRequirements.snapshot_id` |
| Recommender | matching results and requirements from that snapshot |
| Resume extractor | no job data; a user-provided resume is its input |

The MS2 Compose deployment maps these components to three containers:

| Container | Versioned inputs and storage |
| --- | --- |
| `api` (also used by the one-shot preparation command) | Image contains `snap_2026-10-14`, the 239-job JSONL and vector files identified by `data/processed/refresh_manifest.json`, and `aliases-v0.5-conservative`. Python dependencies use `src/api-service/uv.lock`. Extractor, retrieval, matcher, and recommender share this image. Synthetic/user inputs and run outputs live in `runtime-data`. |
| `pgvector` | `pgvector/pgvector:0.8.2-pg17`; `rag-data` stores 1,038 chunks for the same snapshot and `jd-chunks-1500-overlap-200-gemini-v1`. Preparation verifies source hashes and embedding metadata before reuse. |
| `frontend` | Serves version-controlled HTML/CSS/JavaScript and vendored React through nginx; no dataset or Python environment. It reads results through the API. |

`careergraph.sqlite` is the versioned handoff copy, not an additional running
database service. The offline JD parser has its own Dockerfile, `pyproject.toml`,
and `uv.lock`; the interactive demo uses the validated prepared snapshot instead
of paying to reparse every job on startup. Container image build instructions
and authentication prerequisites are in [RUN_MS2.md](RUN_MS2.md).

When a new batch is introduced, update this table or record the new snapshot
ID in the run instructions. Resume files and request preferences are separate
user inputs, not job-data snapshots.

The interactive API also reads `data/processed/job_embeddings.jsonl`, a fixed
index of 239 vectors keyed by job and snapshot ID. Its retrieval step refuses
stale vectors when the job or parsed-JD inputs change. SQLite is still a
versioned handoff snapshot rather than the API's live read path: the matcher
reads `job.json` and `jd_requirements.jsonl` for the selected jobs.

With `compose.rag.yaml`, the separate `careergraph_jd_chunks` pgvector table
stores original-JD chunks for the same snapshot. Rows retain source hash and
offsets, embedding title, Gemini model/region/dimensions, and chunk version
`jd-chunks-1500-overlap-200-gemini-v1`. `prepare-rag` reuses exact matching rows
and replaces a changed job atomically after its new embeddings succeed. The
named `rag-data` volume preserves the index. Requests reject missing, incomplete,
or stale chunks. Preparing chunks does not modify `job_embeddings.jsonl`.
