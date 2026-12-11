"""Real local HTTP calls exercise retries, source validation and score caching."""
import copy
from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time

from google.api_core.exceptions import PreconditionFailed
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src" / "jd-parser"))
import cg_v5  # noqa: E402
from careergraph_jobs.classifier import ClassifierClient, ClassifierUnavailable  # noqa: E402 - component path
from careergraph_jobs.storage import ObjectStore  # noqa: E402 - component path

TEXT = "Requirements\n\n- Experience with Python\nBenefits"
MODEL = "model3-sha256-" + "a" * 64
OTHER = "model3-sha256-" + "b" * 64


FIELDS = ("n", "text", "section_heading", "sub_heading", "is_heading", "had_bullet",
          "ends_with_colon", "has_digit", "n_words", "src")


def prediction(text=TEXT, model=MODEL, score=0.001):
    """The v5 service's answer: cg_v5.prepare lines with G, S, I. ``score`` is S for every line,
    or a function line text -> (G, S, I)."""
    lines = []
    for r in cg_v5.prepare(text):
        g, s, i = score(r["text"]) if callable(score) else (0.0, score, 0.0)
        lines.append({**{k: r[k] for k in FIELDS}, "G": g, "S": s, "I": i})
    return {"model": model, "lines": lines}


@contextmanager
def endpoint(*, model=MODEL, responses=None, metadata_status=200, score=0.001):
    state = {"model": model, "gets": 0, "posts": 0, "responses": list(responses or [])}

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, body):
            raw = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            try:
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass  # Expected when the client times out in the retry test.

        def do_GET(self):
            assert self.path == "/metadata"
            state["gets"] += 1
            self.send(metadata_status, {"model": state["model"]})

        def do_POST(self):
            assert self.path == "/predict"
            state["posts"] += 1
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            action = state["responses"].pop(0) if state["responses"] else None
            if action == "timeout":
                time.sleep(0.15)
            if isinstance(action, int):
                self.send(action, {"error": "temporary"})
            else:
                body = action if isinstance(action, dict) else prediction(request["description_text"], state["model"], score)
                self.send(200, body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    state["url"] = f"http://127.0.0.1:{server.server_port}"
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def client(tmp_path, service, **kwargs):
    return ClassifierClient(ObjectStore(str(tmp_path)), service["url"], backoff=0, **kwargs)


def test_cache_keeps_every_line_and_ignores_native_keep(tmp_path):
    with endpoint() as service:
        api = client(tmp_path, service)
        first, second = api.classify(TEXT), api.classify(TEXT)
        assert not first.cache_hit and second.cache_hit
        assert first.predictions == second.predictions == prediction()
        assert [row["n"] for row in first.predictions["lines"]] == [1, 2, 3]
        assert first.predictions["lines"][1]["section_heading"] == "Requirements"
        assert (service["gets"], service["posts"]) == (2, 1)
        assert second.http_attempts == {"/metadata": 1, "/predict": 0}
        record = api.store.read_json(first.cache_key)
        assert record["source_sha256"] == hashlib.sha256(TEXT.encode()).hexdigest()


def test_new_weights_or_source_miss_the_cache(tmp_path):
    with endpoint() as service:
        api = client(tmp_path, service)
        first = api.classify(TEXT)
        service["model"] = OTHER
        second = api.classify(TEXT)
        third = api.classify(TEXT + "\nSQL required")
        assert len({row.cache_key for row in [first, second, third]}) == 3
        assert service["posts"] == 3


@pytest.mark.parametrize("first", [429, 500, 503, "timeout"])
def test_transient_failure_then_success(tmp_path, first):
    with endpoint(responses=[first]) as service:
        result = client(tmp_path, service, timeout=0.05, max_attempts=2).classify(TEXT)
        assert result.http_attempts["/predict"] == service["posts"] == 2
        assert not result.failures


@pytest.mark.parametrize("status,expected_calls", [(503, 3), (400, 1), (401, 1), (404, 1)])
def test_retry_budget_and_permanent_errors(tmp_path, status, expected_calls):
    with endpoint(responses=[status] * 3) as service:
        with pytest.raises(ClassifierUnavailable) as error:
            client(tmp_path, service).classify(TEXT)
        assert service["posts"] == expected_calls
        assert str(status) in error.value.failures[0]["error"]
        assert not list(tmp_path.rglob("*.json"))


@pytest.mark.parametrize("damage", ["missing", "duplicate", "text", "number", "score", "nan", "bool", "row", "model"])
def test_invalid_prediction_is_not_cached_or_retried(tmp_path, damage):
    bad = copy.deepcopy(prediction())
    if damage == "missing":
        bad["lines"].pop()
    elif damage == "duplicate":
        bad["lines"].append(bad["lines"][0])
    elif damage == "text":
        bad["lines"][0]["text"] = "not the source"
    elif damage == "number":
        bad["lines"][0]["n"] = 999
    elif damage in {"score", "nan", "bool"}:
        bad["lines"][0]["S"] = {"score": 1.1, "nan": float("nan"), "bool": True}[damage]
    elif damage == "row":
        bad["lines"][0] = None
    else:
        bad["model"] = OTHER
    with endpoint(responses=[bad]) as service:
        with pytest.raises(ClassifierUnavailable):
            client(tmp_path, service).classify(TEXT)
        assert service["posts"] == 1
        assert not list(tmp_path.rglob("*.json"))


def test_fixed_legacy_version_is_rejected_before_prediction(tmp_path):
    with endpoint(model="careergraph-line-classifier-v1") as service:
        with pytest.raises(ClassifierUnavailable):
            client(tmp_path, service).classify(TEXT)
        assert service["posts"] == 0


def test_metadata_outage_uses_its_own_retry_budget(tmp_path):
    with endpoint(metadata_status=503) as service:
        with pytest.raises(ClassifierUnavailable):
            client(tmp_path, service, max_attempts=2).classify(TEXT)
        assert service["gets"] == 2 and service["posts"] == 0


def test_explicit_backup_is_versioned_and_reused(tmp_path):
    with endpoint(responses=[503] * 3) as primary, endpoint(model=OTHER) as backup:
        api = client(tmp_path, primary, backup_url=backup["url"])
        first = api.classify(TEXT)
        assert first.model == OTHER and first.endpoint_url == backup["url"]
        assert len(first.failures) == 1 and primary["posts"] == 3
        primary["responses"] = [503] * 3
        second = api.classify(TEXT)
        assert second.cache_hit and backup["posts"] == 1


def test_corrupt_cache_is_reported_without_overwriting_or_calling_model(tmp_path):
    with endpoint() as service:
        api = client(tmp_path, service)
        result = api.classify(TEXT)
        record = api.store.read_json(result.cache_key)
        record["predictions"]["lines"].pop()
        api.store.write_json(result.cache_key, record, create_only=False)
        with pytest.raises(ValueError, match="differ"):
            api.classify(TEXT)
        assert service["posts"] == 1


@pytest.mark.parametrize("conflict", [FileExistsError, PreconditionFailed])
def test_concurrent_cache_creation_reuses_valid_winner(tmp_path, monkeypatch, conflict):
    with endpoint() as service:
        api = client(tmp_path, service)
        original = api.store.write_json

        def competing_write(key, value):
            original(key, value)
            raise conflict("already exists")

        monkeypatch.setattr(api.store, "write_json", competing_write)
        result = api.classify(TEXT)
        assert result.predictions == prediction()


def test_environment_configuration(tmp_path, monkeypatch):
    monkeypatch.setenv("CAREERGRAPH_CLASSIFIER_URL", "https://model.example")
    monkeypatch.setenv("CAREERGRAPH_CLASSIFIER_BACKUP_URL", "https://backup.example")
    monkeypatch.setenv("CAREERGRAPH_CLASSIFIER_TIMEOUT_SECONDS", "12")
    monkeypatch.setenv("CAREERGRAPH_CLASSIFIER_MAX_ATTEMPTS", "2")
    api = ClassifierClient.from_env(ObjectStore(str(tmp_path)))
    assert api.urls == ["https://model.example", "https://backup.example"]
    assert (api.timeout, api.max_attempts) == (12, 2)


def test_pinned_model_drift_is_rejected_before_prediction(tmp_path):
    with endpoint(model=OTHER) as service:
        with pytest.raises(ClassifierUnavailable, match="pinned"):
            client(tmp_path, service).classify(TEXT, expected_models={service["url"]: MODEL})
        assert service["posts"] == 0


def test_private_cloud_run_url_gets_an_id_token(tmp_path, monkeypatch):
    from google.oauth2 import id_token

    calls = []
    monkeypatch.setattr(id_token, "fetch_id_token", lambda request, audience: calls.append(audience) or "tok")
    api = ClassifierClient(ObjectStore(str(tmp_path)), "https://line-classifier-v5-abc.a.run.app")
    assert api._headers(api.urls[0]) == {"Authorization": "Bearer tok"}
    assert api._headers(api.urls[0]) == {"Authorization": "Bearer tok"} and len(calls) == 1   # cached
    assert api._headers("http://127.0.0.1:9") == {}
