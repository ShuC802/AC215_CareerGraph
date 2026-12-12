#!/usr/bin/env bash
# One-time setup in the ML project so .github/workflows/ml.yml (retraining) and
# .github/workflows/preprocess.yml (publishing) can run from the main branch.
# Run by a project owner in Cloud Shell:   bash scripts/setup_ml_retraining_gcp.sh
# Safe to re-run. Review before running: it changes who may act in the project.
#
# What it does:
#   1. Lets GitHub tokens from main (instead of ms4-jasper) use the existing provider
#      careergraph-github/careergraph-branch. The repository restriction stays.
#   2. Creates careergraph-ml-ci, the identity ml.yml acts as. It may only push images to the
#      ms3 repository, write pipeline outputs to the bucket, start Vertex pipelines, and run
#      them as the existing trainer account. It cannot change IAM or deploy services.
#      The image publisher keeps its narrower rights (it still cannot start Vertex runs).
set -euo pipefail

PROJECT="${PROJECT:-ms3-run-513900}"
REGION="${REGION:-us-central1}"
REPO="${REPO:-ShuC802/AC215_CareerGraph}"
POOL="${POOL:-careergraph-github}"
PROVIDER="${PROVIDER:-careergraph-branch}"
BUCKET="${BUCKET:-ms3_data_ingestion}"
REGISTRY="${REGISTRY:-ms3}"
RUNNER="${RUNNER:-careergraph-trainer@${PROJECT}.iam.gserviceaccount.com}"   # pipeline steps run as this
CI_NAME=careergraph-ml-ci
CI_SA="$CI_NAME@$PROJECT.iam.gserviceaccount.com"
NUMBER="$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')"

retry() {   # a new service account takes up to a minute to be visible to other services
  for attempt in 1 2 3 4 5 6 7 8; do
    "$@" && return 0
    echo "  not ready yet, retrying in 15 s ($attempt/8)"
    sleep 15
  done
  return 1
}

gcloud services enable aiplatform.googleapis.com iamcredentials.googleapis.com sts.googleapis.com \
  cloudresourcemanager.googleapis.com iam.googleapis.com --project "$PROJECT"

echo "1. Provider $PROVIDER: accept tokens from $REPO main"
gcloud iam workload-identity-pools providers update-oidc "$PROVIDER" \
  --project "$PROJECT" --location global --workload-identity-pool "$POOL" \
  --attribute-condition "assertion.repository == '$REPO' && assertion.ref == 'refs/heads/main'"

echo "2. Service account $CI_SA"
gcloud iam service-accounts describe "$CI_SA" --project "$PROJECT" >/dev/null 2>&1 ||
  gcloud iam service-accounts create "$CI_NAME" --project "$PROJECT" \
    --display-name "CareerGraph ML retraining from GitHub"

retry gcloud iam service-accounts add-iam-policy-binding "$CI_SA" --project "$PROJECT" \
  --role roles/iam.workloadIdentityUser \
  --member "principalSet://iam.googleapis.com/projects/$NUMBER/locations/global/workloadIdentityPools/$POOL/attribute.repository/$REPO" >/dev/null
retry gcloud artifacts repositories add-iam-policy-binding "$REGISTRY" --project "$PROJECT" \
  --location "$REGION" --member "serviceAccount:$CI_SA" --role roles/artifactregistry.writer >/dev/null
retry gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" \
  --member "serviceAccount:$CI_SA" --role roles/storage.objectUser >/dev/null
retry gcloud projects add-iam-policy-binding "$PROJECT" --member "serviceAccount:$CI_SA" \
  --role roles/aiplatform.user --condition None >/dev/null
retry gcloud iam service-accounts add-iam-policy-binding "$RUNNER" --project "$PROJECT" \
  --member "serviceAccount:$CI_SA" --role roles/iam.serviceAccountUser >/dev/null

cat <<EOF

Done. Add these repository variables in GitHub
(Settings > Secrets and variables > Actions > Variables):

  ML_GCP_PROJECT    $PROJECT
  ML_GCP_REGION     $REGION
  ML_WIF_PROVIDER   projects/$NUMBER/locations/global/workloadIdentityPools/$POOL/providers/$PROVIDER
  ML_CI_SA          $CI_SA
  ML_PIPELINE_SA    $RUNNER
  ML_PIPELINE_ROOT  gs://$BUCKET/vertex-pipelines
  ML_IMAGE_REPO     $REGION-docker.pkg.dev/$PROJECT/$REGISTRY/line-classifier-train

Then: GitHub > Actions > ML retraining > Run workflow (branch main).
EOF
