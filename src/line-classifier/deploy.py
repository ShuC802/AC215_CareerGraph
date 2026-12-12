"""Deploy a registered classifier version to the Cloud Run service, verify it, roll back on failure.

    1. wait while a careergraph-daily pipeline run is in progress (its parse step pins the classifier
       model for the whole run; changing it mid-run fails the run)
    2. copy the version's checkpoints to MODELS_URI/serving/mlflow-v<N>/ (never overwritten)
    3. new Cloud Run revision with MODEL_URI pointing at that folder; 100% of traffic to it
    4. GET /metadata must return the fingerprint of exactly those checkpoints
       (server.model_version); otherwise traffic goes back to the previous revision and this fails
Rolling back later is a traffic switch:
    gcloud run services update-traffic line-classifier-v5 --to-revisions <previous revision>=100
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cloud" / "line_classifier_serve"))

RUN_API = "https://run.googleapis.com/v2"
DAILY_PIPELINE = "careergraph-daily"
BUSY = {"PIPELINE_STATE_QUEUED", "PIPELINE_STATE_PENDING", "PIPELINE_STATE_RUNNING", "PIPELINE_STATE_CANCELLING"}


class DeployError(RuntimeError):
    pass


def session():
    import google.auth
    from google.auth.transport.requests import AuthorizedSession

    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    return AuthorizedSession(creds)


def fingerprint(model_dir: Path) -> str:
    from server import model_version

    return model_version(model_dir)


# ------------------------------------------------------------------ 1. daily run
def daily_run_busy(http, project: str, region: str) -> list[str]:
    url = f"https://{region}-aiplatform.googleapis.com/v1/projects/{project}/locations/{region}/pipelineJobs"
    r = http.get(url, params={"pageSize": 50, "orderBy": "create_time desc"})
    r.raise_for_status()
    busy = []
    for job in r.json().get("pipelineJobs", []):
        name = job.get("pipelineSpec", {}).get("pipelineInfo", {}).get("name", "") or job.get("displayName", "")
        if name.startswith(DAILY_PIPELINE) and job.get("state") in BUSY:
            busy.append(job.get("displayName", job.get("name", "?")))
    return busy


def wait_for_daily_run(http, project: str, region: str, max_minutes: float = 180, poll_seconds: float = 120,
                       sleep=time.sleep, log=print) -> None:
    deadline = time.monotonic() + max_minutes * 60
    while True:
        busy = daily_run_busy(http, project, region)
        if not busy:
            return
        if time.monotonic() > deadline:
            raise DeployError(f"daily run still in progress after {max_minutes} minutes: {busy}")
        log(f"daily run in progress ({busy[0]}); waiting {poll_seconds:.0f}s before deploying")
        sleep(poll_seconds)


# ------------------------------------------------------------------ 3. Cloud Run
def _wait_operation(http, op: dict, timeout: float = 900, sleep=time.sleep) -> None:
    name = op.get("name")
    deadline = time.monotonic() + timeout
    while not op.get("done"):
        if time.monotonic() > deadline:
            raise DeployError(f"Cloud Run operation {name} did not finish in {timeout:.0f}s")
        sleep(5)
        r = http.get(f"{RUN_API}/{name}")
        r.raise_for_status()
        op = r.json()
    if op.get("error"):
        raise DeployError(f"Cloud Run operation failed: {op['error']}")


def get_service(http, project, region, service) -> dict:
    r = http.get(f"{RUN_API}/projects/{project}/locations/{region}/services/{service}")
    r.raise_for_status()
    return r.json()


def _update(http, svc: dict, sleep=time.sleep) -> dict:
    r = http.patch(f"{RUN_API}/{svc['name']}", json=svc)
    if r.status_code >= 400:
        raise DeployError(f"Cloud Run update refused ({r.status_code}): {r.text[:500]}")
    _wait_operation(http, r.json(), sleep=sleep)
    return get_service_by_name(http, svc["name"])


def get_service_by_name(http, name: str) -> dict:
    r = http.get(f"{RUN_API}/{name}")
    r.raise_for_status()
    return r.json()


def set_model_uri(http, svc: dict, model_uri: str, label: str, sleep=time.sleep) -> dict:
    """New revision with MODEL_URI=model_uri, all traffic on the latest revision."""
    svc = dict(svc)
    template = dict(svc["template"])
    template.pop("revision", None)          # let Cloud Run name the new revision
    containers = [dict(c) for c in template["containers"]]
    env = [e for e in containers[0].get("env", []) if e.get("name") != "MODEL_URI"]
    containers[0]["env"] = env + [{"name": "MODEL_URI", "value": model_uri}]
    template["containers"] = containers
    template["labels"] = {**template.get("labels", {}), "model": label}
    svc["template"] = template
    svc["traffic"] = [{"type": "TRAFFIC_TARGET_ALLOCATION_TYPE_LATEST", "percent": 100}]
    return _update(http, svc, sleep=sleep)


def route_to_revision(http, svc: dict, revision: str, sleep=time.sleep) -> dict:
    svc = dict(svc, traffic=[{"type": "TRAFFIC_TARGET_ALLOCATION_TYPE_REVISION",
                              "revision": revision.split("/")[-1], "percent": 100}])
    return _update(http, svc, sleep=sleep)


# ------------------------------------------------------------------ 4. verify
def id_token(audience: str) -> str:
    try:
        import google.auth.transport.requests
        from google.oauth2 import id_token as idt

        return idt.fetch_id_token(google.auth.transport.requests.Request(), audience)
    except Exception:      # user credentials (Cloud Shell): ask gcloud
        return subprocess.check_output(["gcloud", "auth", "print-identity-token"], text=True).strip()


def served_model(url: str, token: str | None = None) -> str:
    import requests

    r = requests.get(url.rstrip("/") + "/metadata", headers={"Authorization": f"Bearer {token or id_token(url)}"},
                     timeout=300)
    r.raise_for_status()
    return r.json()["model"]


def verify(url: str, expected: str, metadata=served_model, attempts: int = 5, sleep=time.sleep) -> None:
    last = None
    for i in range(attempts):
        try:
            last = metadata(url)
            if last == expected:
                return
        except Exception as e:      # cold start, 5xx: try again
            last = f"{type(e).__name__}: {e}"
        sleep(10 * (i + 1))
    raise DeployError(f"{url}/metadata returned {last!r}, expected {expected!r}")


# ------------------------------------------------------------------ all steps
def deploy(model_dir: Path, serving_uri: str, label: str, project: str, region: str, service: str,
           publish, http=None, metadata=served_model, sleep=time.sleep, log=print, wait_minutes: float = 180) -> dict:
    """model_dir holds a local copy of the 3 checkpoints (to compute the fingerprint).
    publish(name, uri) puts checkpoint `name` at uri (a server-side copy in GCS). Returns deployment facts."""
    from server import CHECKPOINTS

    http = http or session()
    expected = fingerprint(model_dir)
    log(f"{label}: checkpoint fingerprint {expected}")
    wait_for_daily_run(http, project, region, max_minutes=wait_minutes, sleep=sleep, log=log)
    log(f"copying the checkpoints to {serving_uri}")
    for name in CHECKPOINTS:
        publish(name, f"{serving_uri.rstrip('/')}/{name}")
    before = get_service(http, project, region, service)
    previous = before.get("latestReadyRevision", "")
    log(f"deploying {label}: MODEL_URI={serving_uri} (previous revision {previous.split('/')[-1]})")
    after = set_model_uri(http, before, serving_uri, label, sleep=sleep)
    revision = after.get("latestReadyRevision", "")
    try:
        verify(after["uri"], expected, metadata=metadata, sleep=sleep)
    except DeployError:
        if previous:
            log(f"verification failed; routing traffic back to {previous.split('/')[-1]}")
            route_to_revision(http, after, previous, sleep=sleep)
        raise
    log(f"serving {label} on revision {revision.split('/')[-1]}; /metadata = {expected}")
    return {"revision": revision.split("/")[-1], "previous_revision": previous.split("/")[-1],
            "model_uri": serving_uri, "fingerprint": expected, "url": after["uri"]}
