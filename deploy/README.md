# Deploying CareerGraph to Kubernetes (GKE)

`deploy/__main__.py` is a Pulumi program. One `pulumi up` creates everything below;
`pulumi destroy` removes it again.

```
Internet ──► https://<global IP with dashes>.sslip.io ──► Ingress (Google HTTPS load balancer,
                              │                          managed certificate, HTTP → HTTPS)
                              │   (first entry point, kept for now: http://<regional IP> ──► Service "frontend")
                              │
                     frontend pods ×1+ (nginx: the page, and /api/ → api)
                              │
                     Service "api" (internal only, port 8000)
                              │
                     api pods ×1+ ──► Vertex AI (LLM, embeddings)
                         │      ──► gs://ms3-run-513900-careergraph/careergraph-v6   job releases (read only)
                         └──────► gs://<project>-careergraph-runs/runs    run status + results, shared by all api pods
```

| Created | Why |
|---|---|
| GKE **Autopilot** cluster `careergraph` | Google runs the machines; we pay per pod |
| Global IP `careergraph-web-ip`, Ingress, Google-managed certificate | HTTPS at a stable address for the QR code. The hostname comes from the free sslip.io service (`34-1-2-3.sslip.io` resolves to `34.1.2.3`), so no domain has to be bought |
| Regional IP `careergraph-ip` | The first, HTTP-only address. Kept until the HTTPS one is checked, then removed with `pulumi config set keepHttpEntry false` |
| Bucket `<project>-careergraph-runs` | Any api pod can answer any poll; private; objects deleted after 7 days |
| Service account `careergraph-app` + Workload Identity | Pods call Vertex AI and read the buckets **without a key file** |
| Deployments `api`, `frontend` (1 pod each, scaled up for demos) | Rolling updates one pod at a time; a pod is only used after `/health` answers |

**Live deployment:** project `careergraph-511700`, cluster `careergraph` in
`us-central1`, public URL **https://8-232-64-172.sslip.io** (HTTPS, see [HTTPS address](#https-address)). Job data is read from the
pipeline's bucket in another project (`ms3-run-513900-careergraph`, read-only grant).

**Cost.** One api pod (1 CPU, 2 GB) and one frontend pod cost about $1.6 a day,
plus about $0.6 for the load balancer; the cluster fee is covered by Google's
free tier (one Autopilot cluster per billing account). Each sample-resume run
costs a few cents of model calls. Scale up only for demos, and run
`pulumi destroy` after the course. To pause without deleting anything:
`kubectl -n careergraph scale deployment/api deployment/frontend --replicas=0`
(the load balancer still costs about $0.6 a day; CD smoke tests fail while paused).

## First deployment (once)

Everything runs in [Cloud Shell](https://shell.cloud.google.com) (top-right
terminal icon in the Google Cloud console), which already has `gcloud`,
`kubectl` and `gke-gcloud-auth-plugin`, and is logged in as you. You need Owner
on the deploy project and on the project that owns the job-data bucket.

**1. CI/CD access.**

```bash
git clone https://github.com/ShuC802/AC215_CareerGraph.git && cd AC215_CareerGraph
bash scripts/setup_cicd_gcp.sh <PROJECT_ID>
```

Add the five repository variables it prints in GitHub (Settings → Secrets and
variables → Actions → **Variables**). The script is safe to run again.

**2. First images.** Merge a pull request into `main` (or run the CD workflow
by hand). It pushes `api:<sha>` and `frontend:<sha>`; its deploy job is skipped
because there is no cluster yet. Copy the full 40-character commit SHA.

**3. Create the cluster and the app** (10–15 minutes):

```bash
curl -fsSL https://get.pulumi.com | sh && export PATH=$HOME/.pulumi/bin:$PATH
gcloud storage buckets create gs://<PROJECT_ID>-pulumi-state --location us-central1 --uniform-bucket-level-access
cd ~/AC215_CareerGraph/deploy
pulumi login gs://<PROJECT_ID>-pulumi-state       # Pulumi's record of what it created
export PULUMI_CONFIG_PASSPHRASE=""                # this stack stores no secrets
pulumi stack init prod
pulumi config set gcp:project <PROJECT_ID>
pulumi config set gcp:region us-central1
pulumi config set imageTag <COMMIT_SHA_FROM_STEP_2>
pulumi install
pulumi preview                                    # read the plan
pulumi up                                         # type "yes"
```

In a new Cloud Shell session, run the `export` lines and `cd` again first.

**4. Check it.**

```bash
pulumi stack output public_url                    # open it; the first load may take 1-2 minutes
gcloud container clusters get-credentials careergraph --location us-central1 --project <PROJECT_ID>
kubectl -n careergraph get pods                   # api and frontend: Running, 1/1
```

Run the sample resume once on the site, then confirm the run was stored in the
shared bucket: `gcloud storage ls gs://<PROJECT_ID>-careergraph-runs/runs/resume-runs/`.

**5. Turn on automatic deploys.** Add `GKE_CLUSTER=careergraph`,
`GKE_LOCATION=us-central1`, `K8S_NAMESPACE=careergraph` and
`PUBLIC_URL=http://<ip>` (no trailing slash) as repository variables, then run
the CD workflow by hand once (Actions → CD → Run workflow): all three jobs
should be green, including "Deploy to GKE and smoke-test the public URL".

## HTTPS address

`pulumi up` creates the HTTPS entry point next to the first HTTP one, so the
site stays up while it is set up.

```bash
pulumi stack output https_url                          # e.g. https://34-1-2-3.sslip.io
kubectl -n careergraph get ingress careergraph-web     # ADDRESS shows the global IP after 5-10 minutes
kubectl -n careergraph describe managedcertificate careergraph-cert | grep -A3 "Status:"
```

The certificate goes from `Provisioning` to `Active` within 15–60 minutes;
until then the HTTPS address gives a certificate error, which is expected.
When it is `Active`:

1. Open the `https_url`, run the sample resume once, and check that
   `http://...sslip.io` redirects to `https://`.
2. Set the GitHub repository variable `PUBLIC_URL` to the `https_url` (no
   trailing slash) and run the CD workflow by hand: the smoke test now checks
   the HTTPS site.
3. Make the QR code for the `https_url`.
4. Optional, saves about $0.6 a day: `pulumi config set keepHttpEntry false`
   and `pulumi up` remove the first HTTP entry point.

## Manual scaling (the MS5 demo)

```bash
kubectl -n careergraph get deployment api                  # READY 1/1
kubectl -n careergraph scale deployment/api --replicas=3
kubectl -n careergraph get pods -l app=api -o wide --watch  # Pending -> Running; READY 0/1 -> 1/1 (Ctrl+C)
kubectl -n careergraph get deployment api                  # READY 3/3
# while 3 pods run: start a sample-resume run on the site; it finishes normally,
# because every pod reads run status from the shared bucket
kubectl -n careergraph scale deployment/api --replicas=1   # back down after the demo
```

Autopilot adds machines for new pods by itself, so a new pod can take 1–3
minutes to start. To keep a new count after the next `pulumi up`, also run
`pulumi config set apiReplicas 3`.

## Rollouts without errors

Behind the Google load balancer, a new pod is "ready" for Kubernetes some
seconds before the load balancer sends it traffic, and a stopping pod is
removed from the load balancer some seconds late. The first HTTPS deploy hit
this gap and the smoke test got HTTP 502. Three things close it: frontend pods
wait 20 s before stopping and count as available only after 15 s
(`preStop`, `minReadySeconds`), api pods wait 10 s before stopping, and CD
waits for five good answers in a row from the public URL before its smoke test.

## Changing the setup

Edit `__main__.py`, then `pulumi preview` (shows what would change) and `pulumi up`.
New app versions do **not** go through Pulumi: CD changes the image tag with
`kubectl set image`. `pulumi up` asks the cluster (with `kubectl`, so run
`get-credentials` first in a new Cloud Shell) which images are running and keeps
them, so a configuration change never rolls the app back. `imageTag` is only
used for the very first deployment.

Check the program without Google Cloud (mocked resources; CI runs this too):
`uv run --no-project --with-requirements deploy/requirements.txt --with pytest python -m pytest -q deploy/test_program.py`.

## Known limitations

- The HTTPS hostname belongs to the free sslip.io service. If that service is
  down, the name does not resolve; the certificate and the IP keep working, and a
  bought domain can replace it by changing `hostname` in `__main__.py`.
- While matching runs, the page shows the shortlist and then the final cards; the
  card-by-card progress seen locally is not shown on Kubernetes.
- A pod being replaced gets 5 minutes to finish its runs. A run still going after
  that stays "running" and must be submitted again.
- Each api pod handles 2 runs at a time (`CAREERGRAPH_RUN_WORKERS`); more
  visitors wait in that pod's queue. Scale up before the showcase.
- A brand-new project needs the Cloud Resource Manager and IAM APIs. The
  setup script and the Pulumi program now enable them; the first deployment
  hit this and needed `gcloud services enable cloudresourcemanager.googleapis.com`.
