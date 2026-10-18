# Docker Compose and GCP VM demo

This is a single-VM deployment of the current React + FastAPI demo. It runs the
already parsed 239-job snapshot and saved job vectors. New resume uploads trigger
resume extraction, retrieval, detailed matching, and recommendation. No JD batch
parsing is part of an interactive request. Cloud Run is a separate later step.

## What runs where

| Component | Container | Network | Persistent state |
| --- | --- | --- | --- |
| Static React page and reverse proxy | `frontend` (nginx) | VM loopback `127.0.0.1:8080` only | None |
| FastAPI and one background run worker | `api` | Compose network only, port 8000 | `runtime-data` volume at `/app/runtime` |
| Vertex MaaS and embeddings | Google Cloud API | Outbound HTTPS from `api` | Google Cloud service |

The API image contains `data/jobs/job.json`, parsed requirements, saved job
embeddings, aliases, and the sample resume. A changed job snapshot or vector file
requires an image rebuild. `runtime-data` holds uploaded resumes, profiles, logs,
caches, and recommendations; it survives a container restart but belongs to this
VM. Do not publish it or include it in a source archive.

There is no GitHub token, OpenAI API key, or Google service-account JSON in the
VM image. A GCP project ID is an identifier, not a credential. On a VM, Google
Application Default Credentials (ADC) use its attached service account. Do not
copy the local `.env` or local ADC JSON onto the VM.

## Local Docker Desktop run

From the repository root, create an untracked `.env` containing at least
`GCP_PROJECT_ID=ms2-run`. The model defaults are `openai/gpt-oss-120b-maas` for
both resume extraction and matching; override `RESUME_MODEL` or `OPENAI_MODEL`
in `.env` only when deliberately changing models. The local override mounts the
existing ADC credential file read-only. In PowerShell:

```powershell
gcloud auth application-default login
gcloud auth application-default set-quota-project ms2-run
$env:GOOGLE_APPLICATION_CREDENTIALS_FILE = "$env:APPDATA/gcloud/application_default_credentials.json"
docker compose -f compose.yaml -f compose.local.yaml up -d --build
```

Open `http://127.0.0.1:8080`. To inspect service output, run
`docker compose -f compose.yaml -f compose.local.yaml logs -f api`. Shut it down
with `docker compose -f compose.yaml -f compose.local.yaml down`; omit `-v` so
saved runs are retained. The existing non-Docker VS Code flow on ports 5173 and
8000 remains available.

## Proposed VM deployment sequence (not yet provisioned)

1. Use the dedicated `ms2-run` GCP project. Confirm billing, Agent Platform API,
   Vertex model availability, and an organization-approved VM zone before
   provisioning. Create a user-managed service account with the minimum Vertex
   prediction permissions; attach it to the VM with the `cloud-platform` OAuth
   scope. Do not create or download a service-account key.
2. Create one Linux VM with Docker Engine and the Compose plugin. For the demo,
   propose `e2-standard-2` (2 vCPU, 8 GiB RAM) with a 30 GiB boot disk, then
   adjust after reviewing expected use and cost. Grant SSH access through IAP.
   Do not open ports 8000 or 8080 in the VPC firewall. Choose either private VM
   egress through Cloud NAT, or an external IP with restrictive inbound firewall
   rules, after deciding the network/cost tradeoff.
3. Transfer a source archive made from a committed revision through the IAP SSH
   tunnel. `git archive` includes tracked source and data but excludes ignored
   `.env`, local ADC, and `runtime/`. Verify the archive contains the 239-job
   files and `data/processed/job_embeddings.jsonl` before transfer. This avoids
   placing a GitHub personal access token or deploy key on the VM.
4. Create an untracked VM `.env` with `GCP_PROJECT_ID=ms2-run` and optional model
   settings. Run `docker compose up -d --build` from the extracted repository.
   Use only `compose.yaml` on the VM; `compose.local.yaml` is for local ADC.
5. On the presenter's laptop, open an IAP-backed SSH tunnel from local port 8080
   to VM loopback port 8080. Browse `http://127.0.0.1:8080`. The frontend and
   API remain inaccessible through the VM's public address. Other demo viewers
   require their own authorized tunnel or a later authenticated public frontend.

The exact VM name, zone, egress design, service account, firewall changes, and
cost should be reviewed before any cloud resource is created. No VM has been
created by this deployment-file change.

## Operational limits

- One API process has one queued background worker. A restart can interrupt an
  active run; uploaded resumes and traces remain on the `runtime-data` volume.
- The volume contains personal resume material. Restrict VM, Docker, and IAP
  access; remove old runs when they are no longer needed. No automatic retention
  policy or application-level user login is implemented for this demo.
- The current first-time detailed match can still take minutes. Compose does not
  change the model latency. The UI shows preliminary retrieval candidates and
  partial detailed results while the run proceeds.
- Before moving to Cloud Run, background work and local run storage need a
  durable design. This Compose configuration is for a single persistent VM.
