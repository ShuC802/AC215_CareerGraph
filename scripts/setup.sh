#!/usr/bin/env bash
# Deploy the CareerGraph daily job pipeline into one GCP project, from settings in .env.
#
#   cp .env.example .env        # set PROJECT_ID (and anything else you want to change)
#   bash scripts/setup.sh           everything below, in order (safe to re-run)
#   bash scripts/setup.sh pipeline  after code changes: rebuild the job-pipeline image + spec, update the launcher
#   bash scripts/setup.sh classifier  rebuild and redeploy the v5 classifier service
#   bash scripts/setup.sh run       start one run now and wait for the launcher (the pipeline keeps running in Vertex)
#   bash scripts/setup.sh accept run_YYYY-MM-DD [attempt]   accept a reviewed red run (default attempt 2)
#
# ML workflow (v5 line classifier; MLflow tracking, see cloud/line_classifier_train/README.md):
#   bash scripts/setup.sh train-image     build the GPU training image (once per code change)
#   bash scripts/setup.sh train [smoke]   upload the training data, submit the Vertex pipeline
#                                         prepare -> baseline -> train (T4) -> evaluate (gate) -> register -> deploy
#   bash scripts/setup.sh mlflow-ui       browse runs and model versions (Cloud Shell Web Preview, port 8080)
#   bash scripts/setup.sh promote VERSION serve any MLflow version by hand (same deploy step; e.g. go back to 1)
#   bash scripts/setup.sh github-trigger [OWNER/REPO]   let GitHub Actions retrain on new data / code (retrain.yml)
#
# Creates (names come from .env):
#   APIs; bucket gs://$BUCKET; Artifact Registry repo $AR_REPO;
#   service accounts: $RUNTIME_SA (pipeline steps), $LAUNCHER_SA (submits the Vertex run),
#     $SCHEDULER_SA (starts the launcher), $CLASSIFIER_SA (classifier service, no roles);
#   Cloud Run service $CLASSIFIER_SERVICE (private); Cloud Run job $LAUNCHER_JOB;
#   Cloud Scheduler job $SCHEDULER_JOB ($SCHEDULE, $TIME_ZONE).
# Changing projects = a new .env + this script; nothing in the code names a project.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
[[ -f .env ]] || { echo "Missing .env: cp .env.example .env and set PROJECT_ID" >&2; exit 1; }
set -a
# shellcheck disable=SC1091
source .env
set +a
[[ "${PROJECT_ID:-}" && "$PROJECT_ID" != YOUR_PROJECT_ID ]] || { echo "Set PROJECT_ID in .env" >&2; exit 1; }

STORE="gs://$BUCKET/$STORE_PREFIX"
SPEC="$STORE/specs/daily_pipeline.yaml"
PIPELINE_ROOT="$STORE/vertex-pipelines"
AR="$REGION-docker.pkg.dev/$PROJECT_ID/$AR_REPO"
TAG="$(git rev-parse --short HEAD 2>/dev/null || date +%Y%m%d-%H%M%S)-$(date +%m%d%H%M)"
sa() { echo "$1@$PROJECT_ID.iam.gserviceaccount.com"; }
RUNTIME="$(sa "$RUNTIME_SA")" LAUNCHER="$(sa "$LAUNCHER_SA")"
SCHEDULER="$(sa "$SCHEDULER_SA")" CLASSIFIER="$(sa "$CLASSIFIER_SA")"
G=(--project "$PROJECT_ID" --quiet)
step() { printf '\n== %s\n' "$*"; }

# ML workflow settings. Defaults keep an older .env working.
MLFLOW_STORE="${MLFLOW_STORE:-$STORE/mlflow}"
TRAIN_DATA_URI="${TRAIN_DATA_URI:-$STORE/ml/line-classifier/data/v5}"
TRAIN_ROOT="$STORE/ml/line-classifier/training"
ML_VENV="${ML_VENV:-/tmp/careergraph-ml}"   # under /tmp: the Cloud Shell home disk has only 5 GB

apis() {
  step "Enable APIs"
  gcloud services enable run.googleapis.com aiplatform.googleapis.com artifactregistry.googleapis.com \
    cloudbuild.googleapis.com cloudscheduler.googleapis.com iam.googleapis.com iamcredentials.googleapis.com \
    storage.googleapis.com logging.googleapis.com "${G[@]}"
}

storage_and_registry() {
  step "Bucket $BUCKET and Artifact Registry $AR_REPO"
  gcloud storage buckets describe "gs://$BUCKET" "${G[@]}" >/dev/null 2>&1 ||
    gcloud storage buckets create "gs://$BUCKET" --location "$REGION" --uniform-bucket-level-access "${G[@]}"
  gcloud artifacts repositories describe "$AR_REPO" --location "$REGION" "${G[@]}" >/dev/null 2>&1 ||
    gcloud artifacts repositories create "$AR_REPO" --repository-format docker --location "$REGION" "${G[@]}"
}

accounts() {
  step "Service accounts and roles"
  for name in "$RUNTIME_SA" "$LAUNCHER_SA" "$SCHEDULER_SA" "$CLASSIFIER_SA"; do
    gcloud iam service-accounts describe "$(sa "$name")" "${G[@]}" >/dev/null 2>&1 ||
      gcloud iam service-accounts create "$name" --display-name "CareerGraph $name" "${G[@]}"
  done
  local bind=(--condition None --quiet)
  for who in "$RUNTIME" "$LAUNCHER"; do
    gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" --member "serviceAccount:$who" \
      --role roles/storage.objectAdmin "${G[@]}" >/dev/null
    gcloud projects add-iam-policy-binding "$PROJECT_ID" --member "serviceAccount:$who" \
      --role roles/aiplatform.user "${bind[@]}" >/dev/null
  done
  gcloud projects add-iam-policy-binding "$PROJECT_ID" --member "serviceAccount:$RUNTIME" \
    --role roles/logging.logWriter "${bind[@]}" >/dev/null
  if [[ "$LLM_PROJECT" != "$PROJECT_ID" ]]; then
    gcloud projects add-iam-policy-binding "$LLM_PROJECT" --member "serviceAccount:$RUNTIME" \
      --role roles/aiplatform.user "${bind[@]}" >/dev/null
  fi
  # The launcher submits Vertex runs that execute as the runtime account.
  gcloud iam service-accounts add-iam-policy-binding "$RUNTIME" --member "serviceAccount:$LAUNCHER" \
    --role roles/iam.serviceAccountUser "${G[@]}" >/dev/null
  # Cloud Build's account (the Compute Engine default account in newer projects) pushes the images,
  # writes build logs, and uploads the compiled pipeline spec into the bucket.
  local build
  build="$(gcloud builds get-default-service-account "${G[@]}" --format 'value(serviceAccountEmail)' 2>/dev/null || true)"
  build="${build##*/}"
  [[ "$build" ]] || build="$(gcloud projects describe "$PROJECT_ID" --format 'value(projectNumber)')@cloudbuild.gserviceaccount.com"
  echo "Cloud Build runs as $build"
  gcloud artifacts repositories add-iam-policy-binding "$AR_REPO" --location "$REGION" \
    --member "serviceAccount:$build" --role roles/artifactregistry.writer "${G[@]}" >/dev/null
  gcloud projects add-iam-policy-binding "$PROJECT_ID" --member "serviceAccount:$build" \
    --role roles/logging.logWriter "${bind[@]}" >/dev/null
  gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" --member "serviceAccount:$build" \
    --role roles/storage.objectAdmin "${G[@]}" >/dev/null
}

check_llm() {
  step "Check $LLM_MODEL on Vertex ($LLM_PROJECT)"
  local code
  code="$(curl -s -o /tmp/careergraph_llm_check.json -w '%{http_code}' \
    -H "Authorization: Bearer $(gcloud auth print-access-token)" -H 'Content-Type: application/json' \
    "https://aiplatform.googleapis.com/v1/projects/$LLM_PROJECT/locations/global/endpoints/openapi/chat/completions" \
    -d "{\"model\": \"$LLM_MODEL\", \"max_tokens\": 50, \"messages\": [{\"role\": \"user\", \"content\": \"Reply with OK\"}]}")"
  if [[ "$code" != 200 ]]; then
    echo "LLM check failed (HTTP $code): $(head -c 300 /tmp/careergraph_llm_check.json)" >&2
    echo "Enable $LLM_MODEL in Vertex AI Model Garden for project $LLM_PROJECT, then re-run." >&2
    exit 1
  fi
  echo "LLM OK"
}

classifier() {
  # The image holds code only; each revision reads its checkpoints from MODEL_URI at start-up.
  # A rebuild keeps the revision's current MODEL_URI, so it never changes which model is served.
  local image="$AR/line-classifier-v5:$TAG" model_uri before after
  model_uri="$(current_model_uri)"
  model_uri="${model_uri:-$MODELS_URI}"
  before="$(served_model)"
  for s in 1 2 3; do
    gcloud storage ls "$model_uri/model3label_v5_s$s.pt" "${G[@]}" >/dev/null 2>&1 || {
      echo "Missing $model_uri/model3label_v5_s$s.pt. Upload the three checkpoints first (cloud/README.md, step 1)." >&2; exit 1; }
  done
  step "v5 classifier: build $image (code only)"
  gcloud builds submit --config cloud/line_classifier_serve/cloudbuild.yaml --substitutions "_IMAGE=$image" "${G[@]}" .
  gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" --member "serviceAccount:$CLASSIFIER" \
    --role roles/storage.objectViewer "${G[@]}" >/dev/null
  step "v5 classifier: deploy Cloud Run service $CLASSIFIER_SERVICE (private), MODEL_URI=$model_uri"
  gcloud run deploy "$CLASSIFIER_SERVICE" --image "$image" --region "$REGION" --service-account "$CLASSIFIER" \
    --no-allow-unauthenticated --cpu 2 --memory 4Gi --concurrency 4 --min-instances 0 --max-instances 4 \
    --timeout 120 --set-env-vars "MODEL_URI=$model_uri" "${G[@]}"
  gcloud run services add-iam-policy-binding "$CLASSIFIER_SERVICE" --region "$REGION" \
    --member "serviceAccount:$RUNTIME" --role roles/run.invoker "${G[@]}" >/dev/null
  # The training pipeline's deploy step (runs as $RUNTIME_SA) rolls out new revisions of this service.
  gcloud run services add-iam-policy-binding "$CLASSIFIER_SERVICE" --region "$REGION" \
    --member "serviceAccount:$RUNTIME" --role roles/run.developer "${G[@]}" >/dev/null
  gcloud iam service-accounts add-iam-policy-binding "$CLASSIFIER" --member "serviceAccount:$RUNTIME" \
    --role roles/iam.serviceAccountUser "${G[@]}" >/dev/null
  after="$(served_model)"
  echo "Served model: ${after:-unknown}"
  if [[ "$before" && "$after" && "$before" != "$after" ]]; then
    echo "WARNING: the served model changed (was $before). Roll back with:" >&2
    echo "  gcloud run services update-traffic $CLASSIFIER_SERVICE --region $REGION --to-revisions <previous>=100" >&2
    exit 1
  fi
}

current_model_uri() {
  gcloud run services describe "$CLASSIFIER_SERVICE" --region "$REGION" "${G[@]}" --format json 2>/dev/null |
    python3 -c 'import json, sys
try:
    svc = json.load(sys.stdin)
except ValueError:
    sys.exit()
for c in svc["spec"]["template"]["spec"]["containers"]:
    for e in c.get("env", []):
        if e["name"] == "MODEL_URI":
            print(e.get("value", ""))' || true
}

served_model() {   # the /metadata fingerprint of the live service, empty if there is none
  local url
  url="$(classifier_url 2>/dev/null || true)"
  [[ "$url" ]] || return 0
  curl -s --max-time 300 -H "Authorization: Bearer $(gcloud auth print-identity-token)" "$url/metadata" |
    python3 -c 'import json, sys; print(json.load(sys.stdin).get("model", ""))' 2>/dev/null || true
}

classifier_url() {
  gcloud run services describe "$CLASSIFIER_SERVICE" --region "$REGION" "${G[@]}" --format 'value(status.url)'
}

pipeline() {
  local image="$AR/job-pipeline:$TAG" url
  url="$(classifier_url)"
  [[ "$url" ]] || { echo "Classifier service $CLASSIFIER_SERVICE not found: run bash scripts/setup.sh classifier" >&2; exit 1; }
  step "Job pipeline: build $image, compile the daily pipeline, upload $SPEC"
  gcloud builds submit --config cloud/cloudbuild.job_pipeline.yaml "${G[@]}" \
    --substitutions "_IMAGE=$image,_LLM_PROJECT=$LLM_PROJECT,_SPEC=$SPEC" .
  step "Launcher: Cloud Run job $LAUNCHER_JOB"
  gcloud run jobs deploy "$LAUNCHER_JOB" --image "$image" --region "$REGION" --service-account "$LAUNCHER" \
    --max-retries 0 --task-timeout 600 --args "$(launcher_args "$url")" "${G[@]}"
}

# The launcher's arguments, ';'-separated (gcloud's ^;^ form) because PROVIDERS may contain commas.
launcher_args() {
  local args="^;^--store;$STORE;launch;--project;$PROJECT_ID;--region;$REGION;--model;$LLM_MODEL"
  args+=";--template;$SPEC;--pipeline-root;$PIPELINE_ROOT;--service-account;$RUNTIME;--classifier-url;$1"
  [[ "${PROVIDERS:-}" ]] && args+=";--providers;$PROVIDERS"
  echo "$args"
}

schedule() {
  step "Cloud Scheduler: $SCHEDULER_JOB at '$SCHEDULE' ($TIME_ZONE)"
  gcloud run jobs add-iam-policy-binding "$LAUNCHER_JOB" --region "$REGION" \
    --member "serviceAccount:$SCHEDULER" --role roles/run.invoker "${G[@]}" >/dev/null
  local verb=create
  gcloud scheduler jobs describe "$SCHEDULER_JOB" --location "$REGION" "${G[@]}" >/dev/null 2>&1 && verb=update
  gcloud scheduler jobs "$verb" http "$SCHEDULER_JOB" --location "$REGION" --schedule "$SCHEDULE" \
    --time-zone "$TIME_ZONE" --http-method POST --attempt-deadline 300s \
    --uri "https://run.googleapis.com/v2/projects/$PROJECT_ID/locations/$REGION/jobs/$LAUNCHER_JOB:run" \
    --oauth-service-account-email "$SCHEDULER" "${G[@]}"
}

run_now() {
  step "Start one run now"
  gcloud run jobs execute "$LAUNCHER_JOB" --region "$REGION" --wait "${G[@]}"
  echo "Submitted. Follow it in Vertex AI > Pipelines (project $PROJECT_ID, region $REGION):"
  echo "  https://console.cloud.google.com/vertex-ai/pipelines/runs?project=$PROJECT_ID"
  echo "Daily report when done: gcloud storage cat $STORE/runs/run_\$(date -u +%F)/report.json"
}

accept() {
  local run_id="${1:?usage: bash scripts/setup.sh accept run_YYYY-MM-DD [attempt]}" attempt="${2:-2}"
  step "Accept $run_id (attempt $attempt): collect is reused, state accepts, parse and publish run"
  gcloud storage cat "$STORE/runs/$run_id/report.json" "${G[@]}" 2>/dev/null || true
  gcloud run jobs execute "$LAUNCHER_JOB" --region "$REGION" --wait "${G[@]}" \
    --args "$(launcher_args "$(classifier_url)");--run-id;$run_id;--attempt;$attempt;--accept-degraded"
}

# ------------------------------------------------------------------ ML workflow
ml_env() {
  if [[ -x "$ML_VENV/bin/python" ]] && "$ML_VENV/bin/python" -c "import mlflow, kfp, google.cloud.aiplatform" 2>/dev/null; then
    return
  fi
  step "Python tools for the ML workflow in $ML_VENV (MLflow, KFP, Vertex SDK; a few minutes, once per Cloud Shell session)"
  python3 -m venv "$ML_VENV"
  PIP_CACHE_DIR=/tmp/careergraph-pip-cache "$ML_VENV/bin/pip" install -q "mlflow==3.18.1" "kfp==2.16.1" \
    "google-cloud-aiplatform>=1.70,<2" "google-cloud-storage>=2.18,<4"
}

train_image() {
  local image="$AR/line-classifier-train:$TAG" commit
  commit="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
  step "Training image: build $image (PyTorch + CUDA, about 10 minutes)"
  gcloud builds submit --config cloud/line_classifier_train/cloudbuild.yaml \
    --substitutions "_IMAGE=$image,_COMMIT=$commit" "${G[@]}" .
  printf '%s\n' "$image" > /tmp/careergraph_train_image.txt
  gcloud storage cp /tmp/careergraph_train_image.txt "$TRAIN_ROOT/image.txt" "${G[@]}"
  echo "Training image recorded in $TRAIN_ROOT/image.txt"
}

train() {
  local smoke="${1:-}" image
  [[ -z "$smoke" || "$smoke" == smoke ]] || { echo "usage: bash scripts/setup.sh train [smoke]" >&2; exit 2; }
  if [[ "${TRAIN_IMAGE:-}" ]]; then        # set by .github/workflows/retrain.yml after it pushed the image
    image="$TRAIN_IMAGE"
    printf '%s\n' "$image" > /tmp/careergraph_train_image.txt
    gcloud storage cp /tmp/careergraph_train_image.txt "$TRAIN_ROOT/image.txt" "${G[@]}"
  else
    image="$(gcloud storage cat "$TRAIN_ROOT/image.txt" "${G[@]}" 2>/dev/null || true)"
  fi
  [[ "$image" ]] || { echo "No training image yet: run bash scripts/setup.sh train-image" >&2; exit 1; }
  ml_env
  step "Training data: data/line-classifier/v5 -> $TRAIN_DATA_URI"
  gcloud storage rsync data/line-classifier/v5 "$TRAIN_DATA_URI" "${G[@]}"
  step "Submit the training pipeline${smoke:+ (smoke: 12 JDs, 1 epoch, never registered)}"
  LINE_CLASSIFIER_TRAIN_IMAGE="$image" "$ML_VENV/bin/python" cloud/line_classifier_pipeline.py \
    --output /tmp/careergraph_line_classifier_pipeline.yaml --submit --project "$PROJECT_ID" --region "$REGION" \
    --service-account "$RUNTIME" --pipeline-root "$TRAIN_ROOT/vertex-pipelines" --store "$MLFLOW_STORE" \
    --data "$TRAIN_DATA_URI" --models-uri "$MODELS_URI" --service "$CLASSIFIER_SERVICE" ${smoke:+--smoke} \
    ${NO_DEPLOY:+--no-deploy}
  echo "When it finishes (about 55 minutes; smoke about 15): bash scripts/setup.sh mlflow-ui"
  echo "A model that passes the gate is deployed by the pipeline itself (unless NO_DEPLOY=1)."
}

mlflow_ui() {
  ml_env
  local dir=/tmp/careergraph-mlflow-ui
  mkdir -p "$dir"
  gcloud storage cp "$MLFLOW_STORE/mlflow.db" "$dir/mlflow.db" "${G[@]}" ||
    { echo "No $MLFLOW_STORE/mlflow.db yet: run bash scripts/setup.sh train first" >&2; exit 1; }
  step "MLflow UI on a copy of $MLFLOW_STORE/mlflow.db"
  echo "Cloud Shell: Web Preview (top right) > Preview on port 8080. Ctrl+C to stop."
  echo "This is a read-only snapshot; changes made in the UI are not saved back."
  MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=true "$ML_VENV/bin/mlflow" ui \
    --backend-store-uri "sqlite:///$dir/mlflow.db" --host 127.0.0.1 --port 8080 --workers 1 \
    --allowed-hosts "localhost*,127.0.0.1*,*.cloudshell.dev" --cors-allowed-origins "https://*.cloudshell.dev"
}

promote() {
  local version="${1:?usage: bash scripts/setup.sh promote VERSION   (MLflow version of line-classifier-v5)}"
  ml_env
  step "Serve MLflow version $version (same deploy as the pipeline: new revision, /metadata check, rollback on failure)"
  "$ML_VENV/bin/python" cloud/line_classifier_train/steps.py promote --store "$MLFLOW_STORE" \
    --version "$version" --models-uri "$MODELS_URI" --project "$PROJECT_ID" --region "$REGION" \
    --service "$CLASSIFIER_SERVICE"
}

github_trigger() {
  # Lets .github/workflows/retrain.yml (main branch of one GitHub repo only) build the training image
  # and submit the training pipeline in this project. Keyless: GitHub OIDC -> Workload Identity.
  local repo="${1:-${GITHUB_REPO:-ShuC802/AC215_CareerGraph}}" name=careergraph-retrainer
  local pool=careergraph-retrain provider=github-main number who
  who="$(sa "$name")"
  number="$(gcloud projects describe "$PROJECT_ID" --format 'value(projectNumber)')"
  step "Retrain trigger for GitHub repo $repo (main branch)"
  gcloud services enable iamcredentials.googleapis.com sts.googleapis.com "${G[@]}"
  if ! gcloud iam service-accounts describe "$who" "${G[@]}" >/dev/null 2>&1; then
    gcloud iam service-accounts create "$name" --display-name "CareerGraph classifier retraining (GitHub)" "${G[@]}"
    echo "Waiting 30s for the new service account to become usable in IAM..."
    sleep 30
  fi
  gcloud artifacts repositories add-iam-policy-binding "$AR_REPO" --location "$REGION" \
    --member "serviceAccount:$who" --role roles/artifactregistry.writer "${G[@]}" >/dev/null
  gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" --member "serviceAccount:$who" \
    --role roles/storage.objectAdmin "${G[@]}" >/dev/null
  for role in roles/aiplatform.user roles/serviceusage.serviceUsageConsumer; do
    gcloud projects add-iam-policy-binding "$PROJECT_ID" --member "serviceAccount:$who" --role "$role" \
      --condition None --quiet >/dev/null
  done
  gcloud iam service-accounts add-iam-policy-binding "$RUNTIME" --member "serviceAccount:$who" \
    --role roles/iam.serviceAccountUser "${G[@]}" >/dev/null
  gcloud iam workload-identity-pools describe "$pool" --location global "${G[@]}" >/dev/null 2>&1 ||
    gcloud iam workload-identity-pools create "$pool" --location global --display-name "CareerGraph retrain" "${G[@]}"
  gcloud iam workload-identity-pools providers describe "$provider" --workload-identity-pool "$pool" \
    --location global "${G[@]}" >/dev/null 2>&1 ||
    gcloud iam workload-identity-pools providers create-oidc "$provider" --workload-identity-pool "$pool" \
      --location global --issuer-uri https://token.actions.githubusercontent.com \
      --attribute-mapping "google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref" \
      --attribute-condition "assertion.repository == '$repo' && assertion.ref == 'refs/heads/main'" "${G[@]}"
  gcloud iam service-accounts add-iam-policy-binding "$who" --role roles/iam.workloadIdentityUser \
    --member "principalSet://iam.googleapis.com/projects/$number/locations/global/workloadIdentityPools/$pool/attribute.repository/$repo" \
    "${G[@]}" >/dev/null
  cat <<EOF

Done. In GitHub ($repo): Settings > Secrets and variables > Actions > Variables, add
  RETRAIN_GCP_PROJECT_ID  $PROJECT_ID
  RETRAIN_GCP_REGION      $REGION
  RETRAIN_WIF_PROVIDER    projects/$number/locations/global/workloadIdentityPools/$pool/providers/$provider
  RETRAIN_SA              $who
Then Actions > "Retrain classifier" > Run workflow (or push a change under data/line-classifier/ to main).
EOF
}

summary() {
  cat <<EOF

Done.
  data store       $STORE
  classifier       $(classifier_url)
  pipeline spec    $SPEC
  launcher job     $LAUNCHER_JOB   (runs as $LAUNCHER)
  schedule         $SCHEDULE $TIME_ZONE  -> $SCHEDULER_JOB
Start a run now:   bash scripts/setup.sh run
Run the app on this data: set CAREERGRAPH_DATA_STORE=$STORE in .env (docker compose).
EOF
}

case "${1:-all}" in
  all) apis; storage_and_registry; accounts; check_llm; classifier; pipeline; schedule; summary ;;
  classifier) classifier ;;
  pipeline) pipeline ;;
  schedule) schedule ;;
  run) run_now ;;
  accept) shift; accept "$@" ;;
  train-image) train_image ;;
  train) shift; train "$@" ;;
  mlflow-ui) mlflow_ui ;;
  promote) shift; promote "$@" ;;
  github-trigger) shift; github_trigger "$@" ;;
  *) echo "usage: bash scripts/setup.sh [all|classifier|pipeline|schedule|run|accept RUN_ID|train-image|train [smoke]|mlflow-ui|promote VERSION|github-trigger [OWNER/REPO]]" >&2; exit 2 ;;
esac
