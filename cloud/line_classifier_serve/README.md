# Serve the completed five-epoch line classifier on Cloud Run

This is a line-filtering API, not the full JD parser. `POST /predict` accepts a
JD's `description_text` and returns each non-empty line with its score and the
validation-selected `keep` decision. It uses the **completed five-epoch** Vertex
model, never the one-epoch smoke model. The exported `encoder/` and `head.pt`
load without another Hugging Face download or training run.

## MS4 version contract

`GET /metadata` returns the same `model` identifier as `POST /predict`:
`careergraph-line-classifier-v2-sha256-<64 hex characters>`. At startup the
server hashes all exported model artifacts and the serving, splitting and
scoring code. This replaces the historical fixed
`careergraph-line-classifier-v1` label. `/health` remains `{"status":"ok"}`.

The [standalone classifier client](../../src/job-pipeline/CLASSIFIER.md) reads
metadata before cache lookup and validates that prediction uses that same
version. It stores all source lines and scores; selection still happens later
at threshold 0.01 plus narrow rescue. The native `keep` flag is retained only
as model metadata. This change does not retrain the model.

## Source model and image

The source is Vertex CustomJob `4745518925947600896`, W&B run
`rbj0y7z7`, under this immutable historical GCS run directory:

```text
gs://ms3_data_ingestion/careergraph/ml/line-classifier/runs/20261111T212746Z-transformer-full/finetune-bge-small-en-v1.5-lr3e-05-e5-s1-extra300-pfix/
```

The serving Dockerfile inherits the previously verified training image digest
`sha256:1c00c2d7aa9b9f67c6b4b71782ea5526dccc69ae9dc11bc21dfe05b1fb04234f`
for the locked Python dependencies and classifier code, then replaces its
entrypoint with the HTTP server. The model files are staged at
`cloud/line_classifier_serve/model/` only for the build and are Git-ignored.
Do not commit model weights.

Verified serving image (November 11, 2026):

```text
us-central1-docker.pkg.dev/ms3-run-513900/ms3/line-classifier-serve@sha256:abb14b817a206a5c4a7222f36a7ebf2f18fbfdedc1b90d327d009e624c0b01db
```

Cloud Build `37566473-170d-43d1-9078-5ccef2886d04` built it successfully
from serving source commit `f5ce56631baa3424b721e05a9c35015b0ca1a87c`
and the exported full-run model. A second Cloud Build
`0b829b94-df24-47d9-9921-cba550706822` used this exact image digest and
passed a real-model HTTP smoke: `/health` returned `ok`, and `/predict` returned
two scored lines for a sample JD. The requirement line scored `0.9956` with
`keep=true`. This proves serving works in the built image. The Cloud Run
deployment and live request are recorded below; JD parsing integration remains
separate.

## Current Cloud Run deployment

The `ms3-model` service in project `ms3-run-513900`, region `us-central1`,
now serves revision `ms3-model-00002-6mv` (November 28, 2026), image:

```text
us-central1-docker.pkg.dev/ms3-run-513900/ms3/line-classifier-serve@sha256:603675b1015762f0dc61a83daffc2a41d5f0ed2b776a26a243975c408980fede
```

Cloud Build `23beea49-c2ef-4fd1-ba0d-8cc77832f026` built and passed a real-model
HTTP smoke test. The build used the immutable November 11 serving image as
its base and overlaid the new server, preserving its exported weights and
inference dependencies. Only the deployed container image changed; resource,
concurrency, timeout, service-account, scaling and access settings were verified
against the previous service configuration.

The model identifier is
`careergraph-line-classifier-v2-sha256-6d348607e40ece037085e59a1019eea470bea4634a3ba94e76930b163c716d62`.
Both the existing public URL
`https://ms3-model-553070656067.us-central1.run.app` and the service's canonical
URL `https://ms3-model-avsnbeymtq-uc.a.run.app` address this service.

The [live client verification](../../deliverables/ms4-classifier-client-validation.json)
used one real JD from prepared run `run_tracker-2026-11-27`: 5,073 characters,
32 source lines and 32 validated scores. Two independent clients used an
isolated GCS cache. The first made one prediction request; the second made
zero prediction requests and retained the same GCS object generation. Each
made one metadata request. This checks transport and caching, not model
classification quality or downstream parsing.

To rebuild from the original exported weights in Cloud Shell, use a clean
`ms4-jasper` checkout:

```bash
PROJECT=ms3-run-513900
SOURCE_COMMIT="$(git rev-parse HEAD)"
MODEL_GCS=gs://ms3_data_ingestion/careergraph/ml/line-classifier/runs/20261111T212746Z-transformer-full/finetune-bge-small-en-v1.5-lr3e-05-e5-s1-extra300-pfix
MODEL_STAGE=cloud/line_classifier_serve/model
mkdir -p "$MODEL_STAGE"
gcloud storage cp --recursive "$MODEL_GCS/encoder" "$MODEL_STAGE/"
gcloud storage cp "$MODEL_GCS/head.pt" "$MODEL_STAGE/head.pt"
test -f "$MODEL_STAGE/encoder/config.json"
test -f "$MODEL_STAGE/head.pt"
sha256sum "$MODEL_STAGE/head.pt" "$MODEL_STAGE/encoder/model.safetensors"
IMAGE="us-central1-docker.pkg.dev/$PROJECT/ms3/line-classifier-serve:${SOURCE_COMMIT}-full-20261111"
gcloud builds submit cloud/line_classifier_serve --project="$PROJECT" \
  --config=cloud/line_classifier_serve/cloudbuild.yaml \
  --substitutions="_IMAGE=$IMAGE"
gcloud artifacts docker images describe "$IMAGE" --project="$PROJECT" \
  --format='value(image_summary.digest)'
```

Record the digest. The image contains the exported full-run model, so neither
Cloud Run nor its service account needs to read GCS at startup. Test locally
before deployment if Docker is available:

```bash
docker run --rm -p 8080:8080 "$IMAGE"
# In another terminal:
curl -sS http://127.0.0.1:8080/health
curl -sS -X POST http://127.0.0.1:8080/predict \
  -H 'Content-Type: application/json' \
  -d '{"description_text":"Requirements:\n- Experience with Python and SQL\n- Excellent communication skills"}'
```

## Deploy in the Google Cloud console

1. Open **Cloud Run > Services > Deploy container** in project
   `ms3-run-513900`; choose **Deploy one revision from an existing container
   image**. Select the verified `line-classifier-serve` digest above.
2. Use service name `ms3-model`, region `us-central1`,
   2 CPUs, 4 GiB memory, container port `8080`, and concurrency `1`. Leave
   minimum instances at `0` for an on-demand class demo. Choose public access
   only if that is the intended teaching-staff access method; otherwise grant
   staff the required invoke permission and use an authenticated request.
3. Create the service and open its URL. `GET /health` should return
   `{"status":"ok"}`. Use the POST request above with the service URL to
   verify actual predictions. Save a screenshot of the response for MS3.
4. Open the service's **Logs** tab. The server records request status, line
   count, and prediction time, plus exceptions; it does not log JD body text.
   Save the image digest and service URL in the MS3 README before submission.

Equivalent Cloud Shell deployment command after building and recording the
verified image digest (use the digest, not a mutable tag):

```bash
gcloud run deploy ms3-model \
  --project=ms3-run-513900 --region=us-central1 \
  --image=us-central1-docker.pkg.dev/ms3-run-513900/ms3/line-classifier-serve@sha256:603675b1015762f0dc61a83daffc2a41d5f0ed2b776a26a243975c408980fede \
  --cpu=2 --memory=4Gi --port=8080 --concurrency=1 \
  --min-instances=0 --timeout=300 --allow-unauthenticated
```

The original service was created in the Cloud Console. The MS4 revision was
updated through the Cloud Run v2 API with update mask `template.containers`;
the command above documents the equivalent image and resource configuration.

The service loads the model once at startup. A first request after scaling from
zero can wait for model load. `GET /health` reports ready only after load. The
service returns `400` for malformed or empty descriptions and `415` for a
non-JSON content type. The maximum request body is 1 MB and the maximum JD text
is 100,000 characters.

`python -m unittest discover -s cloud/line_classifier_serve -p test_server.py -v`
checks the HTTP contract without downloading model files. A real-model request
against the built image is still required before calling deployment ready.
