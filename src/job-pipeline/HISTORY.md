# History seed for the demo

This command imports the existing daily Tracker exports from November 6 onward
and optionally prepares one current recommendation pool with the existing six
preprocessing stages. It does not invoke classifiers/LLMs or the D adapter.

```powershell
$env:PYTHONPATH = "$PWD/src/job-pipeline"
uv run --no-sync --project src/job-pipeline python -m careergraph_jobs `
  --store gs://ms3_data_ingestion/careergraph history `
  --from-date 2026-11-06 --through-date latest --use-current-pool
```

`latest` means the latest archived **daily** export, excluding manual exports.
An explicit end date can be used for a fixed run. Each execution writes a new
history package and updates `history/current.json` after it finishes. To refresh
the package for the December demo, rerun this command after that day's export.
The existing Tracker continues archiving daily exports in the meantime.

`--use-current-pool` attaches the accepted `prepared/current.json` queue from
the daily preprocessing run. Use `--prepare-current` instead when a new
official refresh is needed; it executes the existing six stages. These are
explicit alternatives, so importing history does not repeat completed ATS checks.

## Outputs

`history/current.json` references the package's `manifest.json`, which lists:

- `observations/<date>.jsonl`: target-job observations for each export date,
  retaining Tracker OPEN/CLOSED, company poll status and actual export timestamp.
- `catalog.jsonl`: one latest observed record per canonical Tracker job ID,
  with first/last observation dates. Original `first_seen_at` and `posted_at`
  are retained; importing a job does not invent a first-seen date.
- `versions.jsonl`: one body per `(job_id, content_hash)`, with first/last dates.
- `days.json`: daily counts and references/checksums of the input exports.
- `current_pool.jsonl`, with either pool flag: the queue produced by current
  `validate-export → ingest → screen-titles → refresh-source-jds → check-jds →
  preprocess-finalize`. Its run, check time and quality result are in the manifest.

Title scope and identity use the same existing preprocessing functions. Once a
job enters the historical target set, subsequent observations remain recorded
if its title later leaves scope. Poll failures retain their failed status.

Historical observations describe what the Tracker export contained on that
date. They do not claim the official ATS was rechecked on that date. The current
pool is separately checked/prepared now and is the input for future C/D parsing.
Closed historical jobs are not automatically added to that current pool.

The archive already contains original exports; this package stores target-job
observations and deduplicated bodies rather than another full raw archive.
It does not replay the daily closure/reopening ledger. The current preparation
uses the existing prepared baseline, lifecycle and quality gate unchanged.

## Tests

```sh
uv run --no-sync --project src/job-pipeline python -m pytest -q src/job-pipeline/tests/test_history.py
```

Tests cover cross-date deduplication, body versions, title changes, unknown
first-seen times, original poll status and the existing preprocessing handoff.
