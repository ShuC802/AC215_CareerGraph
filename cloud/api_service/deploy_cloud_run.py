"""Deploy or update the CareerGraph FastAPI service on Cloud Run and optionally query Cloud Logging."""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import google.auth
from google.auth.transport.requests import Request


def _api_request(
    method: str,
    url: str,
    token: str,
    project: str,
    body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {token}")
    req.add_header("X-Goog-User-Project", project)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} on {method} {url}: {detail}") from exc


def deploy_service(
    *,
    project: str,
    region: str,
    service_name: str,
    image_uri: str,
    model_uri: str,
    service_account: str,
    allow_unauthenticated: bool,
) -> dict[str, Any]:
    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    creds.refresh(Request())

    parent = f"projects/{project}/locations/{region}"
    svc_resource = f"{parent}/services/{service_name}"
    base_url = "https://run.googleapis.com/v2"

    env_vars = [
        {"name": "GCP_PROJECT_ID", "value": project},
        {"name": "GOOGLE_CLOUD_PROJECT", "value": project},
    ]
    if model_uri:
        env_vars.append({"name": "SKILL_FACTOR_MODEL_URI", "value": model_uri})

    template: dict[str, Any] = {
        "scaling": {"minInstanceCount": 0, "maxInstanceCount": 2},
        "containers": [
            {
                "image": image_uri,
                "ports": [{"containerPort": 8080}],
                "resources": {"limits": {"cpu": "1", "memory": "1Gi"}},
                "env": env_vars,
            }
        ],
    }
    if service_account:
        template["serviceAccount"] = service_account

    body: dict[str, Any] = {
        "ingress": "INGRESS_TRAFFIC_ALL",
        "template": template,
    }

    exists = True
    try:
        _api_request("GET", f"{base_url}/{svc_resource}", creds.token, project)
    except RuntimeError as exc:
        if "HTTP 404" in str(exc):
            exists = False
        else:
            raise

    if exists:
        print(f"Updating existing Cloud Run service {svc_resource} ...", flush=True)
        op = _api_request("PATCH", f"{base_url}/{svc_resource}", creds.token, project, body)
    else:
        print(f"Creating Cloud Run service {svc_resource} ...", flush=True)
        qs = urllib.parse.urlencode({"serviceId": service_name})
        op = _api_request("POST", f"{base_url}/{parent}/services?{qs}", creds.token, project, body)

    op_name = op.get("name", "")
    if op_name and not op.get("done", False):
        for _ in range(90):
            time.sleep(3)
            creds.refresh(Request())
            st = _api_request("GET", f"{base_url}/{op_name}", creds.token, project)
            if st.get("done"):
                if "error" in st:
                    raise RuntimeError(f"Cloud Run deploy failed: {st['error']}")
                break

    creds.refresh(Request())
    svc = _api_request("GET", f"{base_url}/{svc_resource}", creds.token, project)

    public_invoker_status = "skipped"
    if allow_unauthenticated:
        try:
            pol = _api_request("GET", f"{base_url}/{svc_resource}:getIamPolicy", creds.token, project)
            bindings = pol.get("bindings", [])
            role = "roles/run.invoker"
            has_all = any(b.get("role") == role and "allUsers" in b.get("members", []) for b in bindings)
            if not has_all:
                bindings.append({"role": role, "members": ["allUsers"]})
                _api_request(
                    "POST",
                    f"{base_url}/{svc_resource}:setIamPolicy",
                    creds.token,
                    project,
                    {"policy": {"bindings": bindings, "etag": pol.get("etag", "")}},
                )
            public_invoker_status = "granted_allUsers"
        except RuntimeError as exc:
            public_invoker_status = f"blocked_or_restricted: {exc}"

    return {
        "service_resource": svc_resource,
        "uri": svc.get("uri", ""),
        "latest_ready_revision": svc.get("latestReadyRevision", ""),
        "public_invoker_status": public_invoker_status,
    }


def query_cloud_logs(*, project: str, service_name: str, limit: int = 10) -> list[dict[str, Any]]:
    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    creds.refresh(Request())
    flt = (
        f'resource.type="cloud_run_revision" AND '
        f'resource.labels.service_name="{service_name}" AND '
        f'jsonPayload.component="careergraph-skill-factor-api"'
    )
    resp = _api_request(
        "POST",
        "https://logging.googleapis.com/v2/entries:list",
        creds.token,
        project,
        {
            "resourceNames": [f"projects/{project}"],
            "filter": flt,
            "orderBy": "timestamp desc",
            "pageSize": limit,
        },
    )
    return resp.get("entries", [])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_dep = sub.add_parser("deploy")
    p_dep.add_argument("--project", required=True)
    p_dep.add_argument("--region", default="us-central1")
    p_dep.add_argument("--service", default="careergraph-skill-api")
    p_dep.add_argument("--image-uri", required=True)
    p_dep.add_argument("--model-uri", default="")
    p_dep.add_argument("--service-account", default="")
    p_dep.add_argument("--allow-unauthenticated", action="store_true")

    p_log = sub.add_parser("logs")
    p_log.add_argument("--project", required=True)
    p_log.add_argument("--service", default="careergraph-skill-api")
    p_log.add_argument("--limit", type=int, default=10)

    args = parser.parse_args()
    if args.command == "deploy":
        res = deploy_service(
            project=args.project,
            region=args.region,
            service_name=args.service,
            image_uri=args.image_uri,
            model_uri=args.model_uri,
            service_account=args.service_account,
            allow_unauthenticated=args.allow_unauthenticated,
        )
        print(json.dumps(res, indent=2), flush=True)
        return 0
    if args.command == "logs":
        entries = query_cloud_logs(project=args.project, service_name=args.service, limit=args.limit)
        print(json.dumps(entries, indent=2), flush=True)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
