# GCP setup for each developer's own project

The code uses a managed Model Garden API (MaaS), not a self-hosted GPU. JD
extraction, resume extraction, and matching now all use the shared
OpenAI-compatible client. `OPENAI_MODEL` selects the model for this baseline;
the tasks can be assigned separate models later.

## Create and enable the project

1. For a local run, create your own Google Cloud project and connect your own
   billing account. Record its **project ID**, not just its display name. Do
   not use another team member's project ID. A later shared deployment can
   have a separate project owned by the team.
2. Set a project budget alert in Cloud Billing. A normal alert informs you of
   spending but does not stop billing.
3. Enable `aiplatform.googleapis.com` in APIs & Services.
4. In Model Garden, open the managed **API Service** card for the chosen model
   and click **Enable**. This is separate from deploying model weights to a
   GPU endpoint. Enabling an open MaaS model may require the Consumer Procurement
   Entitlement Manager role; making requests requires Agent Platform User
   (`aiplatform.endpoints.predict`). Ask the project administrator if those
   roles or organization policies block access.

Google's `gpt-oss-20b-maas` MaaS endpoint is deprecated and scheduled to retire
on **2026-10-21**. New project use may already be restricted. The closest
managed alternative is `gpt-oss-120b-maas` (`global`); another low-cost
alternative is `gemma-4-26b-a4b-it-maas` (`global`). Confirm the enabled model
and its region in Model Garden before filling the `.env` file.

## Local Windows and macOS development

Install the Google Cloud CLI, then run these commands in PowerShell (Windows)
or Terminal (macOS):

```sh
gcloud init
gcloud config set project YOUR_PROJECT_ID
gcloud services enable aiplatform.googleapis.com --project YOUR_PROJECT_ID
gcloud auth application-default login
gcloud auth application-default set-quota-project YOUR_PROJECT_ID
```

`gcloud init` and ADC login open an account sign-in flow. The `gcloud` CLI
account and Application Default Credentials (ADC) are separate. This
repository uses each developer's ADC credentials to obtain short-lived Google
access tokens for both MaaS and embeddings. A static API key is not the
configured authentication method. Set the ADC quota project to your own
project, as shown above, and never commit the ADC file.

Copy `.env.example` to `.env` at the repository root, then replace
`YOUR_PROJECT_ID`. For the recommended 120B candidate:

```text
OPENAI_BASE_URL=https://aiplatform.googleapis.com/v1/projects/YOUR_PROJECT_ID/locations/global/endpoints/openapi
OPENAI_MODEL=openai/gpt-oss-120b-maas
RESUME_MODEL=openai/gpt-oss-120b-maas
```

For Gemma 4 26B, use the `global` URL and copy the exact OpenAI-compatible
model ID from its Model Garden API instructions. Its published MaaS model ID is
`gemma-4-26b-a4b-it-maas`; the model region and URL must agree.

From `src/matcher`, `uv run --project . ../../shared/check_vertex.py` is a
one-request connectivity check. The explicit `--project .` ensures uv installs
the matcher's `google-auth` and `openai` dependencies when executing a script
outside that project directory.
Once access is configured, start the JD batch with `--limit 1` and a new output
path before processing the full snapshot; successful per-job parses are saved
in SQLite. Do not commit `.env` or uploaded resumes.

When the app runs on a GCP VM or container service, attach a service account
with Agent Platform User access to that runtime. ADC then uses the attached
identity automatically. For local Docker, the ADC file must be mounted into
the container read-only and its path supplied as
`GOOGLE_APPLICATION_CREDENTIALS`; never bake credentials into an image.
