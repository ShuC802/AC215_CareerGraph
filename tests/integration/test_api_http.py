"""HTTP integration tests against a running CareerGraph API.

These tests talk to the real containers over the network, the same way the
frontend does. They need no Python packages from the app, only pytest.

  CAREERGRAPH_API_URL   API base URL (default http://127.0.0.1:8000)
  CAREERGRAPH_WEB_URL   frontend base URL; when set, the nginx /api proxy is checked too
  CAREERGRAPH_SMOKE     1 = read-only checks only (used after a deploy: no run is
                        started, so no model is called and nothing is written)
"""

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

import pytest

API = os.environ.get("CAREERGRAPH_API_URL", "http://127.0.0.1:8000").rstrip("/")
WEB = os.environ.get("CAREERGRAPH_WEB_URL", "").rstrip("/")
SMOKE = os.environ.get("CAREERGRAPH_SMOKE") == "1"
writes = pytest.mark.skipif(SMOKE, reason="read-only smoke run")


def call(method: str, url: str, body: bytes | None = None, headers: dict | None = None,
         timeout: float = 30) -> tuple[int, dict]:
    request = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status, raw = response.status, response.read()
    except urllib.error.HTTPError as error:
        status, raw = error.code, error.read()
    try:
        return status, json.loads(raw or b"{}")
    except json.JSONDecodeError:
        # e.g. a load balancer's HTML error page: fail with the status, not a JSON error
        pytest.fail(f"{method} {url} -> HTTP {status}, not JSON: {raw[:120]!r}")


def form(fields: dict) -> tuple[bytes, dict]:
    body = urllib.parse.urlencode(fields, doseq=True).encode()
    return body, {"Content-Type": "application/x-www-form-urlencoded"}


def upload(fields: dict, filename: str, content: bytes) -> tuple[bytes, dict]:
    boundary = uuid.uuid4().hex
    parts = []
    for name, values in fields.items():
        for value in values if isinstance(values, list) else [values]:
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="resume_file"; filename="{filename}"\r\n'
                 f"Content-Type: application/octet-stream\r\n\r\n".encode() + content + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), {"Content-Type": f"multipart/form-data; boundary={boundary}"}


def test_health_reports_ok_and_mode():
    status, body = call("GET", f"{API}/health")
    assert status == 200
    assert body["ok"] is True
    assert body["mode"] in {"offline", "online"}


@pytest.mark.skipif(not WEB, reason="CAREERGRAPH_WEB_URL not set")
def test_frontend_proxy_reaches_the_same_api():
    status, body = call("GET", f"{WEB}/api/health")
    assert status == 200 and body["ok"] is True


def test_catalog_lists_jobs_by_role_and_level():
    status, body = call("GET", f"{API}/catalog")
    assert status == 200
    assert body["job_count"] > 0
    assert set(body["counts"]) <= {"DA", "DS", "MLE", "DE"}
    assert sum(n for levels in body["counts"].values() for n in levels.values()) == body["job_count"]


@pytest.mark.parametrize("fields", [
    {"role_families": ["DS"], "levels": ["intern"]},                                   # no resume at all
    {"sample_resume": "true", "role_families": ["CEO"], "levels": ["intern"]},         # unknown role
    {"sample_resume": "true", "role_families": ["DS"], "levels": []},                  # no level
    {"sample_resume": "true", "role_families": ["DS", "DS"], "levels": ["intern"]},    # duplicate role
])
def test_invalid_requests_are_rejected_with_422(fields):
    status, body = call("POST", f"{API}/runs", *form(fields))
    assert status == 422, body


def test_wrong_file_type_is_rejected_with_422():
    body, headers = upload({"role_families": "DS", "levels": "intern"}, "resume.txt", b"plain text")
    status, reply = call("POST", f"{API}/runs", body, headers)
    assert status == 422, reply


@pytest.mark.parametrize("path", ["/runs/0123456789abcdef0123456789abcdef",
                                  "/runs/0123456789abcdef0123456789abcdef/result",
                                  "/runs/not-a-run-id"])
def test_unknown_run_is_404(path):
    status, _ = call("GET", f"{API}{path}")
    assert status == 404


@writes
def test_sample_resume_run_completes_with_job_cards():
    status, created = call("POST", f"{API}/runs", *form({
        "sample_resume": "true", "role_families": ["DS", "MLE"], "levels": ["new_grad"], "fresh": "true"}))
    assert status == 202, created
    run_id = created["run_id"]
    assert len(run_id) == 32

    deadline, state = time.time() + 240, {}
    while time.time() < deadline:
        status, state = call("GET", f"{API}/runs/{run_id}")
        assert status == 200
        if state["status"] in {"complete", "failed", "dispatch_failed"}:
            break
        time.sleep(2)
    assert state.get("status") == "complete", state

    status, result = call("GET", f"{API}/runs/{run_id}/result")
    assert status == 200
    assert result["phase"] == "complete"
    assert 0 < result["showing"] <= 8
    for card in result["jobs"]:
        assert card["role_family"] in {"DS", "MLE"}
        assert card["level"] == "new_grad"
        assert card["action"] in {"apply", "reframe", "build", "needs_review"}
        assert card["url"].startswith("http")
