"""The shared LLM client against a real local HTTP server that speaks the OpenAI chat format.

These tests go through the real `openai` library and real HTTP, so they catch what the
unit tests with fakes cannot: wrong request fields, wrong auth header, how HTTP errors
(429, 500) are retried, and what happens when the model's answer is cut off or not JSON.
No network outside this machine and no model are used.
"""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "shared"))
import llm_client  # noqa: E402


def completion(content: str, finish_reason: str = "stop") -> dict:
    return {"id": "x", "object": "chat.completion", "created": 0, "model": "fake-model",
            "choices": [{"index": 0, "finish_reason": finish_reason,
                         "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}}


class FakeModelServer:
    """Answers POST /v1/chat/completions with the queued (status, body) replies, in order."""

    def __init__(self):
        self.replies: list[tuple[int, dict]] = []
        self.requests: list[dict] = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                server.requests.append({"path": self.path, "auth": self.headers.get("Authorization"),
                                        "body": body})
                status, reply = server.replies.pop(0) if server.replies else (500, {"error": "no reply queued"})
                data = json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()


@pytest.fixture
def model(monkeypatch, tmp_path):
    server = FakeModelServer()
    monkeypatch.setattr(llm_client, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(llm_client.time, "sleep", lambda seconds: None)   # retries without waiting
    monkeypatch.setenv("OPENAI_BASE_URL", server.url)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    for name in ("LLM_JSON_MODE", "LLM_REASONING_EFFORT", "LLM_MAX_TOKENS"):
        monkeypatch.delenv(name, raising=False)
    yield server
    server.httpd.shutdown()


MESSAGES = [{"role": "system", "content": "Answer in JSON."}, {"role": "user", "content": "hi"}]


def test_answer_is_parsed_cached_and_not_requested_twice(model):
    model.replies.append((200, completion('```json\n{"label": "requirement"}\n```')))
    telemetry: dict = {}
    assert llm_client.call_json(MESSAGES, "fake-model", telemetry=telemetry) == {"label": "requirement"}
    assert telemetry["cache_hit"] is False and telemetry["prompt_tokens"] == 11

    request = model.requests[0]
    assert request["path"] == "/v1/chat/completions"
    assert request["auth"] == "Bearer test-key"
    assert request["body"]["model"] == "fake-model"
    assert request["body"]["messages"] == MESSAGES
    assert request["body"]["temperature"] == 0 and request["body"]["max_tokens"] == 8192
    assert "response_format" not in request["body"]          # JSON mode is off by default (gpt-oss loops)

    again: dict = {}
    assert llm_client.call_json(MESSAGES, "fake-model", telemetry=again) == {"label": "requirement"}
    assert again["cache_hit"] is True
    assert len(model.requests) == 1                          # the second answer came from the disk cache


def test_settings_reach_the_server_and_change_the_cache_key(model, monkeypatch):
    model.replies += [(200, completion('{"n": 1}')), (200, completion('{"n": 2}'))]
    assert llm_client.call_json(MESSAGES, "fake-model") == {"n": 1}
    monkeypatch.setenv("LLM_REASONING_EFFORT", "low")
    monkeypatch.setenv("LLM_JSON_MODE", "1")
    monkeypatch.setenv("LLM_MAX_TOKENS", "500")
    assert llm_client.call_json(MESSAGES, "fake-model") == {"n": 2}   # not the cached n=1 answer
    body = model.requests[1]["body"]
    assert body["reasoning_effort"] == "low"
    assert body["response_format"] == {"type": "json_object"}
    assert body["max_tokens"] == 500


@pytest.mark.parametrize("status", [429, 500])
def test_rate_limit_and_server_errors_are_retried(model, status):
    model.replies += [(status, {"error": {"message": "busy"}}), (200, completion('{"ok": true}'))]
    telemetry: dict = {}
    assert llm_client.call_json(MESSAGES, "fake-model", telemetry=telemetry) == {"ok": True}
    assert len(model.requests) == 2 and telemetry["retries"] == 1


def test_client_errors_are_not_retried(model):
    import openai

    model.replies += [(400, {"error": {"message": "bad request"}}), (200, completion('{"ok": true}'))]
    with pytest.raises(openai.BadRequestError):
        llm_client.call_json(MESSAGES, "fake-model")
    assert len(model.requests) == 1


def test_empty_answer_is_asked_again(model):
    model.replies += [(200, completion("")), (200, completion('{"ok": true}'))]
    telemetry: dict = {}
    assert llm_client.call_json(MESSAGES, "fake-model", telemetry=telemetry) == {"ok": True}
    assert telemetry["empty_response_retries"] == 1


def test_three_empty_answers_fail_clearly(model):
    model.replies += [(200, completion(""))] * 3
    with pytest.raises(RuntimeError, match="empty content"):
        llm_client.call_json(MESSAGES, "fake-model")


def test_cut_off_answer_fails_and_is_not_cached(model):
    model.replies += [(200, completion('{"partial": ', finish_reason="length"))]
    with pytest.raises(RuntimeError, match="token limit"):
        llm_client.call_json(MESSAGES, "fake-model")
    assert (llm_client.CACHE_DIR / "last_raw_response.txt").read_text(encoding="utf-8") == '{"partial": '
    assert [p.name for p in llm_client.CACHE_DIR.iterdir()] == ["last_raw_response.txt"]


def test_answer_that_is_not_json_fails_and_is_not_cached(model):
    model.replies += [(200, completion("I cannot help with that."))]
    with pytest.raises(RuntimeError, match="not valid JSON"):
        llm_client.call_json(MESSAGES, "fake-model")
    assert [p.name for p in llm_client.CACHE_DIR.iterdir()] == ["last_raw_response.txt"]
