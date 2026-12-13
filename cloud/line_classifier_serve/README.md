# v5 line classifier service (Cloud Run)

Scores every line of a JD with the v5 classifier: three labels, **G** (who may apply),
**S** (technical work) and **I** (job facts), each in [0, 1], averaged over 3 seeds of a
fine-tuned `BAAI/bge-small-en-v1.5` (CLS embedding + 6 line features -> linear layer -> sigmoid).
Test F1 on 36 held-out JDs: G 0.947, S 0.885, I 0.902.

| Endpoint | Answer |
|---|---|
| `GET /health` | `{"status": "ok"}` |
| `GET /metadata` | `{"model": "careergraph-line-classifier-v5-sha256-<64 hex>"}` |
| `POST /predict` `{"description_text": ...}` | `{"model", "lines": [{n, text, section_heading, sub_heading, is_heading, had_bullet, ends_with_colon, has_digit, n_words, src, G, S, I}]}` |

Lines are made by `src/jd-parser/cg_v5.prepare` and scored by `select_v5.score_lines`; the job
pipeline imports the same files and rejects an answer whose lines differ. The model version
hashes the three checkpoints plus `INFERENCE_VERSION`, so the pipeline's caches change
when either does.

## Build and deploy

Checkpoints (`model3label_v5_s1.pt`, `_s2.pt`, `_s3.pt`) live in
`gs://<bucket>/careergraph/ml/line-classifier/v5/`. `scripts/setup.sh` builds and deploys the
service; by hand:

```bash
gcloud builds submit --config cloud/line_classifier_serve/cloudbuild.yaml \
  --substitutions _IMAGE=$REGION-docker.pkg.dev/$PROJECT/careergraph/line-classifier-v5:latest,_MODELS=gs://$BUCKET/careergraph/ml/line-classifier/v5 .
gcloud run deploy line-classifier-v5 --image $REGION-docker.pkg.dev/$PROJECT/careergraph/line-classifier-v5:latest \
  --region $REGION --cpu 2 --memory 4Gi --no-allow-unauthenticated
```
