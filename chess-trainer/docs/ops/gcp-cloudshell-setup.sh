#!/usr/bin/env bash
# One-time Google-side setup for keyless Replit -> Google Cloud auth (Workload
# Identity Federation). Paste the whole thing into Google Cloud Shell
# (https://shell.cloud.google.com). Idempotent: safe to run again.
#
# It creates no keys. It sets up: a service account, a workload identity pool +
# OIDC provider trusting Repl Identity v2 for THIS app only, the impersonation
# binding, and the two roles the tooling needs (Compute instance admin + read
# project metadata). It ends by printing the one line the workspace needs:
#   WIF_READY project_id=... project_number=...
set -euo pipefail

: "${REPL_ID:?Set REPL_ID to your own app ID}"
POOL="replit-apps"
PROVIDER="replit-identity"
SA="replit-app"

PROJECT_ID="$(gcloud config get-value project 2>/dev/null || true)"
case "${PROJECT_ID}" in
  ""|"(unset)")
    echo "No project selected. Run:  gcloud config set project YOUR_PROJECT_ID  and re-paste." >&2
    exit 1;;
esac
echo "Setting up in project: ${PROJECT_ID}"

# If this errors about billing: link a billing account to the project first.
gcloud services enable iam.googleapis.com cloudresourcemanager.googleapis.com \
  iamcredentials.googleapis.com sts.googleapis.com compute.googleapis.com

PROJECT_NUMBER="$(gcloud projects describe "${PROJECT_ID}" --format='value(projectNumber)')"
SA_EMAIL="${SA}@${PROJECT_ID}.iam.gserviceaccount.com"

gcloud iam service-accounts describe "${SA_EMAIL}" >/dev/null 2>&1 ||
  gcloud iam service-accounts create "${SA}" --display-name="Replit App ${REPL_ID}"

# If create fails saying the pool exists in a deleted state:
#   gcloud iam workload-identity-pools undelete "${POOL}" --location=global
gcloud iam workload-identity-pools describe "${POOL}" --location=global >/dev/null 2>&1 ||
  gcloud iam workload-identity-pools create "${POOL}" --location=global \
    --display-name="Replit Apps"

# Trust tokens for this app id -- including task-container variants, which
# assert "<id>:<suffix>". An exact-match condition silently rejects those.
COND="assertion.repl_id == '${REPL_ID}' || assertion.repl_id.startsWith('${REPL_ID}:')"
OIDC_ARGS=(
  --location=global
  --workload-identity-pool="${POOL}"
  --issuer-uri="https://sts.replit.com"
  --attribute-mapping="google.subject=assertion.sub,attribute.repl_id=assertion.repl_id"
  --attribute-condition="${COND}"
)
if gcloud iam workload-identity-pools providers describe "${PROVIDER}" \
     --location=global --workload-identity-pool="${POOL}" >/dev/null 2>&1; then
  gcloud iam workload-identity-pools providers update-oidc "${PROVIDER}" "${OIDC_ARGS[@]}"
else
  gcloud iam workload-identity-pools providers create-oidc "${PROVIDER}" "${OIDC_ARGS[@]}" \
    --display-name="Replit Identity"
fi

# The provider condition above is the security gate, so the pool as a whole may
# impersonate. Keep this pool exclusive to this app; give other workloads their
# own pool rather than adding providers to this one.
gcloud iam service-accounts add-iam-policy-binding "${SA_EMAIL}" \
  --role="roles/iam.workloadIdentityUser" \
  --member="principalSet://iam.googleapis.com/projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL}/*" \
  >/dev/null

gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
  --member="serviceAccount:${SA_EMAIL}" --role="roles/compute.instanceAdmin.v1" >/dev/null
gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
  --member="serviceAccount:${SA_EMAIL}" --role="roles/browser" >/dev/null

echo
echo "WIF_READY project_id=${PROJECT_ID} project_number=${PROJECT_NUMBER}"
echo "Paste the WIF_READY line back into the Replit chat."
