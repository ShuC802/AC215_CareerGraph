# Prepared JD parsing (MS4 step C)

The entry point is `careergraph_jobs.parsing.parse_run`, implemented by
`prepared_parsing.parse_prepared_run`. It consumes a finalized preprocessing
queue and uses the classifier-first parser. Its deliverable is `ClassifiedJD`:
`candidate_requirements`, `job_conditions` and `technical_context`, with source
evidence and parsing metadata. Parsing does not import or call an adapter and
does not depend on matching/recommendation. Any later matcher conversion is a
separate downstream step.

## Input, identity and execution

At startup, resolve `prepared/current.json` once (or pass `--run-id`), read that
run's `summary.json`, and read its `parse_queue_key`. Verify the queue's
checksum when present, expected count, unique job IDs and each JD's existing
`content_hash`. The same preprocessing hash (`sha256:<exact JD hash>`) is used
for parsing. `source_status` does not filter the queue.

Resolve classifier metadata once, then create an immutable parsing manifest
containing the exact input queue hash, processing identity and available
classifier versions. A default parsing run ID is derived from that manifest.
Changing the JD, model or processing rules creates a different cache identity;
changing an already-frozen run's input or rules is rejected.

For each job:

1. Reuse a validated completion in this parsing run, if present.
2. Look up a complete parse for the same job/JD and all processing versions.
3. Otherwise use B's score cache/client. Predictions must match a classifier
   version pinned in the manifest; deployment drift is reported before scoring.
4. Apply `select_lines` (default 0.01 plus existing narrow rescue), preserving
   headings/OR context, then `parse_selected` with rule extraction and LLM
   structuring. Save checkpoints after local rules and every validated batch.
5. Validate `ClassifiedJD`, original quotes, skill evidence, finite/nonnegative
   years, unique IDs, array categories and job/snapshot identity. Cache the
   complete three-array result independently of downstream schemas.
6. Infer level from the original classified records and current title, then
   save the result and job status. Cache reuse rebinds the current snapshot
   and recomputes level from current metadata.

The parse cache includes the classifier version, JD content hash, job ID,
threshold, selection version, alias-file hash, parser/prompt hashes and LLM
endpoint/model/settings. It is separate from the
score cache; changed parser settings can reuse unchanged classifier scores.

## Downstream boundary

`result_key` points directly to the validated `classified.json`. Consumers join
by `job_id` and `snapshot_id`; source hashes and processing versions stay in the
result. A matcher can consume these arrays directly or convert them separately.
Changing that downstream logic never changes parsing status or its cache key.
The standalone cache uses schema 2 under `derived/jd_parses/v2/`; old adapter-
coupled caches are left untouched and are not reused as standalone results.

## Failure handling and restart

Each job runs in its own spawned process. The parent controls concurrency and
terminates, then kills if necessary, a worker exceeding its total deadline.
It records a crash or timeout, retains artifacts already committed, and
continues other jobs. The deadline covers classifier calls, LLM calls,
repairs and worker storage; bounded parent-side recovery/status persistence
follows after worker termination.

The dedicated C LLM transport disables hidden SDK retries. Timeout, connection
errors, 429 and 5xx get bounded retries; other HTTP failures fail immediately.
The existing parser permits at most two format/evidence repairs after the
initial answer. All calls share the job deadline. Raw requests, responses and
HTTP errors are saved per attempt; SDK credentials are not stored in these
artifacts. The older shared client's nested retry/cache behavior is not used.

| Final status | Meaning | Next execution |
| --- | --- | --- |
| `parsed` | Fresh result validated and saved | Reuse completion |
| `reused` | Valid completion or exact-version cache | Reuse completion |
| `carried_forward` | Fresh attempt failed; newest valid C-format parse for exactly the same job/JD was recovered | Try fresh parsing again |
| `failed` | No valid same-content result is available | Retry |

Carry-forward preserves the old result's identity separately from the
requested identity and retains the failure stage/reason. A changed JD cannot
use the previous JD's quotes. Incompatible/corrupt historical records are not
treated as valid carry-forward results. Legacy MS2 caches are not automatically
converted into the new three-array cache format.

If metadata discovery is unavailable for every endpoint on a new run, record
that once in the manifest and immediately account for each job through
carry-forward/failure, without repeating the same unavailable request per job.
When metadata recovers, start a new parsing run to resolve versions. An explicit
`--parse-run-id` resumes an existing frozen run, enabling already-successful
jobs to be reused even while the endpoint is unavailable.

All outputs are create-only. GCS uses generation-match zero; local artifacts
are atomically linked into place so a killed worker cannot leave a partially
written final JSON file. Concurrent completion/cache winners are validated.
Storage transient errors use three attempts with explicit RPC timeouts;
permission/configuration errors surface as task failures.

## Artifacts and quality gate

```text
parsing/<parse_run_id>/manifest.json
parsing/<parse_run_id>/jobs/<job-key>/completed.json
parsing/<parse_run_id>/jobs/<job-key>/attempts/<attempt-id>/...
parsing/<parse_run_id>/executions/<execution-id>/settings.json
parsing/<parse_run_id>/executions/<execution-id>/statuses.json
parsing/<parse_run_id>/executions/<execution-id>/summary.json
derived/jd_parses/v2/<job-key>/<cache-key>.json
```

An attempt retains classifier cache provenance, selection trace, parser
checkpoints, LLM requests/responses/errors, validated classified output,
level and terminal status, as far as each
stage completed. Cache reuse links back to the originating selection and score
artifacts. Each restart writes a new execution summary and retries failed or
carried-forward jobs without overwriting prior attempts.

The summary counts all four statuses, failure reasons, empty candidate outputs
requiring review, durations and LLM requests. It is persisted before raising
`ParsingDegraded`. All jobs failing always degrades the batch. Otherwise failed
and carried-forward fractions have separate configurable gates. No indexing,
release publication or legacy LLM audit runs in this flow. Selection traces
and extraction evidence are retained for inspection.

Initial defaults: concurrency **2**, job deadline **300 s**, classifier read
timeout **30 s**, LLM timeout **60 s**, at most **3** transport attempts.
Until E calibrates production tolerances, both failure/carry-rate gates default
to **0**. These values are configurable, not measured capacity/latency claims.

## Level policy

Title rules retain intern/campus/new-grad classifications. For ordinary titles,
resolved required experience up to two years gives `new_grad`; a required
minimum over two years sets `recommendation_eligible=false`. OR qualification
paths take the lowest requirement, separate required conditions take the
highest, and textual ranges take the lower bound. Preferred years do not
exclude. Missing or unresolved experience stays eligible with a reason for
review; a degree-only requirement does not invent a zero-year requirement.
The result carries the policy version, source record IDs and reason. App/index
consumption and presentation of unknown level remain later work.

## Running independently

From the repository root, export the usual OpenAI-compatible model settings
and Google ADC, then in PowerShell:

```powershell
$env:PYTHONPATH = "$PWD/src/job-pipeline"
uv run --no-sync --project src/job-pipeline python -m careergraph_jobs `
  --store gs://YOUR_BUCKET/YOUR_PREFIX parse --run-id YOUR_PREPROCESS_RUN `
  --model YOUR_LLM_MODEL --classifier-url YOUR_CLASSIFIER_BASE_URL
```

Omit `--run-id` to resolve the prepared pointer once. Use the summary's
`parse_run_id` with `--parse-run-id` and the original `--run-id` to resume.
`parse --help` lists timeouts, retry counts, aliases, concurrency and quality
gates. A local directory can replace the GCS root.

`cloud/job_pipeline.py --mode preprocess-parse` compiles the seven-task Vertex
spec, with parsing dependent on `finalize-preprocessing-component`. Its
classifier URL and optional backup URL are explicit parameters;
the component sets its own Vertex LLM URL. The publisher uploads an immutable
`preprocess_parse_pipeline-<commit>.yaml`. **Daily scheduling still uses the
six-task preprocessing spec.** Parsing can also run directly against an existing
queue using the command above, without repeating preprocessing or waiting for D.
The historical `full` mode retains the old parser under `legacy-parse` and its
legacy audit/index/release flow for existing reproduction tests.
