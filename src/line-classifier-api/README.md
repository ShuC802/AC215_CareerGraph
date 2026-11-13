# Line-classifier API (MS3, Cloud Run)

HTTP API for the JD line classifier (`src/line-classifier`): send a job description, get one score and keep decision
per line. `keep = true` means a concrete requirement that resume evidence can confirm (see the classifier README).
Served model: model 3 (fine-tuned bge-small, test F1 0.931); fallback: model 1 (TF-IDF + LR, test F1 0.907, no torch).

## Endpoints

| Method | Path | Input | Output |
|---|---|---|---|
| GET | `/health` | – | `status` (`ok` / `model_not_loaded`), `model`, `threshold`, `api_version` |
| POST | `/classify-lines` | JSON `{"description_text": str, "job_id": str (optional)}`, max 50,000 characters | `request_id`, `model`, `threshold`, `n_lines`, `n_kept`, `latency_ms`, `kept_text` (list), `lines` (each: `line_no`, `text`, `section_heading`, `is_heading`, `score`, `keep`) |

Errors: 422 empty or missing text, 413 text too long, 500 internal error (logged). Interactive docs: `<URL>/docs`.

```sh
URL=$(gcloud run services describe careergraph-line-classifier --region us-central1 --format 'value(status.url)')
curl -s $URL/health
curl -s -X POST $URL/classify-lines -H 'Content-Type: application/json' \
  -d '{"job_id": "demo", "description_text": "Minimum requirements\n- Proficiency in SQL\n- Strong communication skills\nBenefits\n- 401(k) match"}'
# -> kept_text: ["Proficiency in SQL"]
```

## Run and test locally (from the repository root)

```sh
uv run --project src/line-classifier-api --group dev pytest src/line-classifier-api/tests     # no model files or network needed
MODEL_DIR=out/line-classifier/tfidf-lr-basic-C4.0-extra300-pfix \
  uv run --project src/line-classifier-api uvicorn app:app --app-dir src/line-classifier-api --port 8080
```

The tests train a small TF-IDF model on the committed labels and check: health, one row per non-empty line, heading
and bullet handling, input validation (422 / 413), the JSON log entry, and a missing model. `SERVED_MODEL_DIR=<model 3
folder>` adds a check of the real served model.

## Deploy to Cloud Run

Model folders are not in git, so first assemble a build folder (code + models), then deploy it with Cloud Build:

```sh
python src/line-classifier-api/prepare_build.py \
  --served out/line-classifier/colab/finetune-bge-small-en-v1.5-lr3e-05-e5-s1-extra300-pfix \
  --fallback out/line-classifier/tfidf-lr-basic-C4.0-extra300-pfix
gcloud run deploy careergraph-line-classifier --source out/line-classifier-api-build --region us-central1 \
  --memory 2Gi --cpu 2 --timeout 60 --max-instances 2 --allow-unauthenticated
```

- The model 3 folder must be exported first (`src/line-classifier/export_finetuned.py`); the image runs offline.
- Image: Python 3.12, torch CPU, ML library versions pinned to `src/line-classifier/uv.lock`; the model loads at start-up
  (about 20 s cold start), then a JD takes well under a second.
- Redeploy: rerun both commands. Switch to the light model without rebuilding:
  `gcloud run services update careergraph-line-classifier --region us-central1 --update-env-vars MODEL_DIR=/app/models/fallback`.
- Cost control: `--max-instances 2`, scales to zero when idle.

## Monitoring

Every request writes one JSON line to stdout; Cloud Run sends it to Cloud Logging as a structured entry:
`event` (`model_loaded`, `classify`, `rejected`, `error`), `request_id`, `job_id`, `model`, `chars`, `n_lines`, `n_kept`,
`latency_ms`; errors include the stack trace. Cloud Run also records request count, latency and instance metrics
(console: Cloud Run → careergraph-line-classifier → Metrics).

```sh
gcloud logging read 'resource.type="cloud_run_revision" AND resource.labels.service_name="careergraph-line-classifier" AND jsonPayload.event="classify"' \
  --limit 20 --format 'table(timestamp, jsonPayload.request_id, jsonPayload.n_lines, jsonPayload.n_kept, jsonPayload.latency_ms)'
```

Logs Explorer: same filter; `severity>=ERROR` shows failures.
