# Classifier client (MS4 step B)

`careergraph_jobs.classifier.ClassifierClient` scores one original JD and caches
the complete response. It does not run the parser or consume the daily queue.
The preprocessing pipeline is unchanged.

## Configuration and one-job command

Export these environment variables in the calling process. The standalone
command does not load `.env` automatically.

| Variable | Meaning | Default |
| --- | --- | --- |
| `CAREERGRAPH_CLASSIFIER_URL` | Base URL, without `/predict` | Required |
| `CAREERGRAPH_CLASSIFIER_BACKUP_URL` | Optional second compatible endpoint | Unset |
| `CAREERGRAPH_CLASSIFIER_TIMEOUT_SECONDS` | Read timeout for each HTTP attempt; connection timeout is at most 5 seconds | `30` |
| `CAREERGRAPH_CLASSIFIER_MAX_ATTEMPTS` | Maximum attempts per HTTP request, including the initial attempt; allowed range 1–5 | `3` |
| `CAREERGRAPH_CLASSIFIER_CACHE_ROOT` | `gs://bucket/prefix` or local directory; alternatively use `--cache-root` | Required |

From the repository root, in PowerShell:

```powershell
$env:PYTHONPATH = "$PWD/src/job-pipeline"
$env:CAREERGRAPH_CLASSIFIER_URL = "https://ms3-model-553070656067.us-central1.run.app"
$env:CAREERGRAPH_CLASSIFIER_CACHE_ROOT = "gs://YOUR_BUCKET/YOUR_PREFIX"
uv run --no-sync --project src/job-pipeline python -m careergraph_jobs.classifier `
  --input data/jobs/job.json --job-id YOUR_JOB_ID --output out/classifier/first.json
uv run --no-sync --project src/job-pipeline python -m careergraph_jobs.classifier `
  --input data/jobs/job.json --job-id YOUR_JOB_ID --output out/classifier/second.json
```

GCS access uses Application Default Credentials. Output files are create-only.
`predictions` contains the complete original endpoint response; other output
fields record the source hash, actual model version, cache key, cache hit,
endpoint used, HTTP attempt counts, and any preceding endpoint failures.

## Version and cache behavior

1. `GET /metadata` returns `{"model": "...-sha256-<64 hex characters>"}`.
   The server computes this fingerprint once at startup from all exported
   model files, including the encoder/tokenizer and head, plus the serving,
   line splitting, and scoring code. It changes when those bytes change.
2. Compute SHA-256 over the **exact original JD text**, including newlines.
3. The cache object is `derived/classifier_scores/v1/<key>.json`, where `key`
   hashes `[source_sha256, model]` as JSON. The object also stores both values
   explicitly, schema version `1`, and the complete predictions.
4. A cache hit is revalidated against the source. It still makes the cheap
   metadata request to detect a model deployment change, but makes **zero
   `/predict` requests**.
5. On a miss, call `POST /predict`, require its model to match metadata, and
   reuse `candidate_selection.validate_predictions` to check every line,
   source text, line number and finite score. A deployment change between
   metadata and prediction is reported rather than cached under the wrong key.
6. Write once. GCS uses `if_generation_match=0` through the existing
   `ObjectStore`. If another worker wins, read and validate that object.

All source lines, including headings and low scores, remain in the cached
response. The client never uses `keep` and has no selection threshold.
`select_lines` later applies the existing **0.01 + narrow rescue** policy.
Changing that policy does not require rescoring the JD or retraining the model.

## Failure behavior

Timeouts, connection failures, HTTP 429 and HTTP 5xx get bounded retries with
1- then 2-second backoff under the default configuration. Other HTTP errors,
invalid JSON, invalid line coverage/scores and version mismatches are not
retried against the same endpoint. If a backup URL is explicitly configured,
the client then tries it, with its own model version and cache identity.
Model1 serving is not implemented here.

If all endpoints fail, `ClassifierUnavailable.failures` records their errors.
Storage and corrupt-cache errors surface directly; they do not cause model
fallback or overwrite existing cache objects. These per-request timeouts are
not a whole-job deadline; the future parsing step will own that deadline and
the batch's per-job statuses.

## Tests

```sh
uv run --no-sync --project src/job-pipeline python -m pytest -q src/job-pipeline/tests/test_classifier.py
uv run --no-sync --project src/api-service python -m pytest -q cloud/line_classifier_serve/test_server.py
```

Client tests use real local HTTP servers and temporary storage, covering full
line preservation, source/model cache invalidation, transient retries,
exhaustion, permanent errors, malformed predictions, version mismatch,
backup use, corrupt cache and concurrent create-only writes. Serving tests
also prove that weight, tokenizer and scoring-code changes alter the version.
All are included in the normal CI suites; no live endpoint or GCS is needed.

The [November 28 live check](../../deliverables/ms4-classifier-client-validation.json)
scored a 5,073-character real JD (32 lines) through the deployed Model3 and
then reused its GCS cache with a new client. Prediction request counts were
**1 then 0**; the cache object's generation was identical. Client durations
including HTTP and GCS operations were 7.500 and 0.843 seconds. This is a
single transport/cache verification, not a classifier-quality benchmark.
