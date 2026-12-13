#!/usr/bin/env bash
# One-time Google Cloud setup so .github/workflows/cd.yml can push images and deploy.
# Run once by a project owner (Cloud Shell works):  bash scripts/setup_cicd_gcp.sh <PROJECT_ID>
# Safe to re-run: steps that already exist are skipped.
#
# Creates:
#   - Artifact Registry Docker repository  <REGION>-docker.pkg.dev/<PROJECT_ID>/careergraph
#   - service account careergraph-deployer (push images, deploy to GKE; nothing else)
#   - GitHub OIDC trust: only the main branch of $GITHUB_REPO may act as that account
# No JSON key is created; GitHub gets a short-lived token per run.
set -euo pipefail

PROJECT_ID="${1:?usage: setup_cicd_gcp.sh <PROJECT_ID>}"
REGION="${REGION:-us-central1}"
REPOSITORY="${REPOSITORY:-careergraph}"
GITHUB_REPO="${GITHUB_REPO:-ShuC802/AC215_CareerGraph}"
POOL="${POOL:-careergraph-github}"
PROVIDER="${PROVIDER:-careergraph-main}"
SA_NAME=careergraph-deployer
SA="$SA_NAME@$PROJECT_ID.iam.gserviceaccount.com"
PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')"

gcloud services enable artifactregistry.googleapis.com container.googleapis.com \
  iamcredentials.googleapis.com sts.googleapis.com cloudresourcemanager.googleapis.com \
  iam.googleapis.com --project "$PROJECT_ID"

gcloud artifacts repositories describe "$REPOSITORY" --location "$REGION" --project "$PROJECT_ID" >/dev/null 2>&1 ||
  gcloud artifacts repositories create "$REPOSITORY" --repository-format docker \
    --location "$REGION" --project "$PROJECT_ID" --description "CareerGraph app images"

gcloud iam service-accounts describe "$SA" --project "$PROJECT_ID" >/dev/null 2>&1 ||
  gcloud iam service-accounts create "$SA_NAME" --project "$PROJECT_ID" \
    --display-name "CareerGraph GitHub deployer"

# A new service account takes up to a minute to be visible to other Google services;
# granting it a role before then fails with "does not exist". Retry for up to 2 minutes.
retry() {
  for attempt in 1 2 3 4 5 6 7 8; do
    "$@" && return 0
    echo "  not ready yet, retrying in 15 s ($attempt/8)"
    sleep 15
  done
  return 1
}

# Push images to this one repository only.
retry gcloud artifacts repositories add-iam-policy-binding "$REPOSITORY" --location "$REGION" \
  --project "$PROJECT_ID" --member "serviceAccount:$SA" --role roles/artifactregistry.writer >/dev/null
# Update Deployments in the project's GKE clusters (no cluster create/delete).
retry gcloud projects add-iam-policy-binding "$PROJECT_ID" --member "serviceAccount:$SA" \
  --role roles/container.developer --condition None >/dev/null

gcloud iam workload-identity-pools describe "$POOL" --location global --project "$PROJECT_ID" >/dev/null 2>&1 ||
  gcloud iam workload-identity-pools create "$POOL" --location global --project "$PROJECT_ID" \
    --display-name "CareerGraph GitHub"

gcloud iam workload-identity-pools providers describe "$PROVIDER" --workload-identity-pool "$POOL" \
  --location global --project "$PROJECT_ID" >/dev/null 2>&1 ||
  gcloud iam workload-identity-pools providers create-oidc "$PROVIDER" \
    --workload-identity-pool "$POOL" --location global --project "$PROJECT_ID" \
    --issuer-uri https://token.actions.githubusercontent.com \
    --attribute-mapping "google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref" \
    --attribute-condition "assertion.repository == '$GITHUB_REPO' && assertion.ref == 'refs/heads/main'"

retry gcloud iam service-accounts add-iam-policy-binding "$SA" --project "$PROJECT_ID" \
  --role roles/iam.workloadIdentityUser \
  --member "principalSet://iam.googleapis.com/projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/$POOL/attribute.repository/$GITHUB_REPO" >/dev/null

cat <<EOF

Done. Add these repository variables in GitHub
(Settings > Secrets and variables > Actions > Variables):

  GCP_PROJECT_ID  $PROJECT_ID
  GCP_REGION      $REGION
  GAR_REPOSITORY  $REPOSITORY
  WIF_PROVIDER    projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/$POOL/providers/$PROVIDER
  DEPLOY_SA       $SA

After the GKE cluster exists, also add GKE_CLUSTER, GKE_LOCATION, K8S_NAMESPACE and PUBLIC_URL.
EOF
