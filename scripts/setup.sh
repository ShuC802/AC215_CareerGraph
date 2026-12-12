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
  step "v5 classifier: stage checkpoints from $MODELS_URI"
  local dir=cloud/line_classifier_serve/model
  mkdir -p "$dir"
  for s in 1 2 3; do
    local name="model3label_v5_s$s.pt"
    [[ -s "$dir/$name" ]] && continue
    gcloud storage cp "$MODELS_URI/$name" "$dir/$name" "${G[@]}" || {
      echo "Missing $MODELS_URI/$name. Upload the three checkpoints first (cloud/README.md, step 1)." >&2; exit 1; }
  done
  local image="$AR/line-classifier-v5:$TAG"
  step "v5 classifier: build $image"
  gcloud builds submit --config cloud/line_classifier_serve/cloudbuild.yaml --substitutions "_IMAGE=$image" "${G[@]}" .
  step "v5 classifier: deploy Cloud Run service $CLASSIFIER_SERVICE (private)"
  gcloud run deploy "$CLASSIFIER_SERVICE" --image "$image" --region "$REGION" --service-account "$CLASSIFIER" \
    --no-allow-unauthenticated --cpu 2 --memory 4Gi --concurrency 4 --min-instances 0 --max-instances 4 \
    --timeout 120 "${G[@]}"
  gcloud run services add-iam-policy-binding "$CLASSIFIER_SERVICE" --region "$REGION" \
    --member "serviceAccount:$RUNTIME" --role roles/run.invoker "${G[@]}" >/dev/null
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
  *) echo "usage: bash scripts/setup.sh [all|classifier|pipeline|schedule|run|accept RUN_ID]" >&2; exit 2 ;;
esac
