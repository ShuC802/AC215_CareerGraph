# Job catalog release: what the app reads

The cloud job pipeline publishes job catalogs; the app reads them. This page is
the interface between the two. `catalog.py` and `retrieve.py` enforce it.

## Where the app looks

| Setting | Effect |
|---|---|
| `CAREERGRAPH_DATA_STORE` unset | Repository baseline: `data/jobs/job.json`, `data/processed/jd_requirements.jsonl`, `data/processed/job_embeddings.jsonl` (239 jobs). Used by CI and the offline demo. |
| `CAREERGRAPH_DATA_STORE=gs://bucket/prefix` (or a local folder) | Reads `live/current.json` → `release_id`, then that release. |
| `CAREERGRAPH_RELEASE_ID=<id>` | Pins one release instead of following `live/current.json`. |

Each request records the release it started with (`release.json` locally,
`request.json` in the cloud run store), so later results never mix releases.
`GET /api/catalog` reports the active release and job counts per role and level;
the frontend shows them in its footer.

## Layout

```text
live/current.json                          {"release_id": "<id>"}
releases/<id>/manifest.json
releases/<id>/jobs.json
releases/<id>/jd_requirements.jsonl
releases/<id>/job_embeddings.jsonl
```

`manifest.json` must contain `release_id` (letters, digits, `_`, `-`),
`jobs_key`, `parses_key`, `vectors_key` (each under `releases/<id>/`),
`artifact_sha256` with `jobs`, `parses`, `vectors` (SHA-256 hex of the exact
bytes), and `indexed_job_count` equal to the number of jobs. A release is
immutable: publish a new ID instead of editing one.

## Contents

- **jobs.json**: a JSON array, one object per job, unique `job_id`. The app uses
  `job_id`, `snapshot_id`, `company`, `title`, `location`, `role_family`
  (`DA`/`DS`/`MLE`/`DE`), `level` (`intern`/`campus`/`new_grad`), `source`
  (for the original link), `description_text`, `content_hash`. Jobs that are not
  entry level must be left out; the preference filter only offers these three levels.
- **jd_requirements.jsonl**: exactly one `JDRequirements` per job in `jobs.json`
  (`schemas/models.py`), same `job_id` and `snapshot_id`. Every `source_quote`
  must occur in that job's `description_text`.
- **job_embeddings.jsonl**: one row per job with `job_id`, `snapshot_id`,
  `content_hash`, `model` = `gemini-embedding-001`, `dimensions` = 768,
  `text_version` = `raw-requirement-text-v1`, `vector` (768 floats), and
  `text_sha256` = SHA-256 of `retrieve.job_text(job, jd)` computed from **this
  release's** parse. A vector made from an older parse of the same job is
  rejected as stale.

Optional: **job_levels.jsonl** (`levels_key`, hash under `artifact_sha256.levels`),
one row per job with `job_id`, `level`, and `level_basis`. When `level_basis` is
`unspecified` (no level in the title and no experience minimum found), the job
card tells the user that the experience level could not be confirmed.

## For the MS4 parsing pipeline

`careergraph_jobs.publish.publish` already writes this layout, but it reads the
legacy flow (`runs/<run_id>/audit_status`, `index_status`). The prepared parsing
flow stores each job's validated `result.json` (`result_key`) and level record
(`level_key`) under `parsing/<parse_run_id>/`. Indexing and publishing need to
read those instead, and take `level` and entry-level eligibility from the
level record when writing `jobs.json`.

## Trying a release locally

`scripts/make_local_release.py` writes a release in this layout from the
baseline files (or any jobs/parses/vectors files), without cloud access:

```sh
uv run --no-sync --project src/api-service python scripts/make_local_release.py --store runtime/local-store --roles DS MLE
```

Then start the API with `CAREERGRAPH_DATA_STORE` set to that folder.
`src/api-service/tests/test_release_flow.py` runs a full offline request
against such a release in CI.
