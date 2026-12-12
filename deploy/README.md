# Deploying CareerGraph to Kubernetes (GKE)

`deploy/__main__.py` is a Pulumi program. One `pulumi up` creates everything below;
`pulumi destroy` removes it again.

```
Internet ──► static IP ──► Service "frontend" (LoadBalancer, port 80)
                              │
                     frontend pods ×2 (nginx: the page, and /api/ → api)
                              │
                     Service "api" (internal only, port 8000)
                              │
                     api pods ×2 ──► Vertex AI (LLM, embeddings)
                         │      ──► gs://ms3-run-513900-careergraph/careergraph-v6   job releases (read only)
                         └──────► gs://<project>-careergraph-runs/runs    run status + results, shared by all api pods
```

| Created | Why |
|---|---|
| GKE **Autopilot** cluster `careergraph` | Google runs the machines; we pay per pod |
| Static IP `careergraph-ip` | The public URL stays the same across redeploys (needed for the QR code) |
| Bucket `<project>-careergraph-runs` | Any api pod can answer any poll; private; objects deleted after 7 days |
| Service account `careergraph-app` + Workload Identity | Pods call Vertex AI and read the buckets **without a key file** |
| Deployments `api`, `frontend` (2 pods each) | Rolling updates one pod at a time; a pod is only used after `/health` answers |

Cost while running: about $4 a day (2 api pods at 1 CPU / 2 GB, 2 frontend pods,
load balancer), plus model calls. Run `pulumi destroy` when the course is over.

## First deployment (once)

Needs: Owner on the deploy project, the gcloud CLI, the Pulumi CLI
(`winget install pulumi` on Windows), Python 3.12.

**1. CI/CD access** (Cloud Shell is easiest):
`bash scripts/setup_cicd_gcp.sh <PROJECT_ID>`, then add the five repository
variables it prints in GitHub (Settings → Secrets and variables → Actions → Variables).

**2. First images.** Merge a pull request into `main`. The CD workflow pushes
`api:<sha>` and `frontend:<sha>` (its deploy step is skipped: no cluster yet).
Copy the full commit SHA from the run.

**3. Create the cluster and the app** (PowerShell; bash is the same except `$env:`):

```powershell
gcloud auth login
gcloud auth application-default login
gcloud components install gke-gcloud-auth-plugin
gcloud storage buckets create gs://<PROJECT_ID>-pulumi-state --location us-central1   # where Pulumi keeps its record

cd deploy
pulumi login gs://<PROJECT_ID>-pulumi-state
$env:PULUMI_CONFIG_PASSPHRASE = ""      # no secrets are stored in this stack
pulumi stack init prod
pulumi config set gcp:project <PROJECT_ID>
pulumi config set gcp:region us-central1
pulumi config set imageTag <COMMIT_SHA_FROM_STEP_2>
pulumi up                              # shows the plan, type "yes"; first run takes 10–15 minutes
```

**4. Check it.**

```powershell
pulumi stack output public_url          # open this in a browser
pulumi stack output get_credentials     # run the command it prints, then:
kubectl -n careergraph get pods
kubectl -n careergraph logs deployment/api
```

**5. Turn on automatic deploys.** Add these repository variables in GitHub:
`GKE_CLUSTER=careergraph`, `GKE_LOCATION=us-central1`, `K8S_NAMESPACE=careergraph`,
`PUBLIC_URL=<public_url from step 4>`. From now on every merge to `main` builds,
rolls out and smoke-tests the new version (see [TESTING.md](../TESTING.md)).

## Manual scaling (the MS5 demo)

```powershell
kubectl -n careergraph get deployment api                 # READY 2/2
kubectl -n careergraph scale deployment/api --replicas=4
kubectl -n careergraph get pods -l app=api --watch        # two new pods: Pending → Running → Ready (Ctrl+C to stop)
kubectl -n careergraph get deployment api                 # READY 4/4
kubectl -n careergraph scale deployment/api --replicas=2  # back down after the demo
```

Runs keep working while pods are added or removed, because run status and
results are in the shared bucket, not on one pod's disk. To make a new count
permanent, `pulumi config set apiReplicas 4` and `pulumi up` (otherwise the next
`pulumi up` goes back to 2).

## Changing the setup

Edit `__main__.py`, then `pulumi preview` (shows what would change) and `pulumi up`.
New app versions do **not** go through Pulumi: CD changes the image tag with
`kubectl set image`, and Pulumi is told to leave the image alone.

Check the program without Google Cloud (mocked resources):
`pip install -r requirements.txt pytest`, then `python -m pytest -q test_program.py`.

## Known limitations

- **HTTP only, no HTTPS.** Uploaded resumes travel unencrypted. For the showcase,
  use the sample resume; HTTPS needs a domain name and a managed certificate.
- While matching runs, the page shows the shortlist and then the final cards; the
  card-by-card progress seen locally is not shown on Kubernetes.
- A pod being replaced gets 5 minutes to finish its runs. A run still going after
  that stays "running" and must be submitted again.
- Each api pod handles 2 runs at a time (`CAREERGRAPH_RUN_WORKERS`); more
  visitors wait in that pod's queue. Scale up before the showcase.
