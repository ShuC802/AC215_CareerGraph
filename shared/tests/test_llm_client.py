"""Unit tests for the shared LLM client: JSON parsing, the disk cache and the retry loop.
No network calls: the cache is pre-filled and the HTTP client is a fake."""

import hashlib
import json
import sys
from pathlib import Path

import httpx
import openai
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "shared"))
import llm_client  # noqa: E402


@pytest.mark.parametrize("text, expected", [
    ('{"a": 1}', {"a": 1}),
    ('```json\n{"a": 1}\n```', {"a": 1}),
    ('Here you go: {"a": {"b": 2}} done', {"a": {"b": 2}}),
    ('<think>reasoning {not json}</think>{"ok": true}', {"ok": True}),
])
def test_parse_json_accepts_common_model_wrappers(text, expected):
    assert llm_client.parse_json(text) == expected


def test_parse_json_raises_when_there_is_no_object():
    with pytest.raises(json.JSONDecodeError):
        llm_client.parse_json("no json here")


def test_call_json_returns_a_cached_answer_without_calling_the_api(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_client, "CACHE_DIR", tmp_path)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://unused.invalid/v1")
    monkeypatch.delenv("LLM_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("LLM_JSON_MODE", raising=False)
    messages = [{"role": "user", "content": "hi"}]
    key_parts = ["http://unused.invalid/v1", "test-model", messages]
    key = hashlib.sha256(json.dumps(key_parts, sort_keys=True).encode()).hexdigest()[:16]
    (tmp_path / f"{key}.json").write_text(json.dumps({"cached": True}))
    telemetry = {}
    assert llm_client.call_json(messages, "test-model", telemetry=telemetry) == {"cached": True}
    assert telemetry["cache_hit"] is True


class FlakyCompletions:
    """Fails with a rate limit a given number of times, then answers."""

    def __init__(self, failures: int):
        self.failures, self.calls = failures, 0

    def create(self, **kwargs):
        self.calls += 1
        if self.calls <= self.failures:
            response = httpx.Response(429, request=httpx.Request("POST", "http://test/v1/chat/completions"))
            raise openai.RateLimitError("rate limited", response=response, body=None)
        return {"answer": kwargs["model"]}


class FakeClient:
    def __init__(self, failures: int):
        self.chat = type("Chat", (), {})()
        self.chat.completions = FlakyCompletions(failures)


def test_backoff_retries_rate_limits_then_succeeds(monkeypatch):
    waits = []
    monkeypatch.setattr(llm_client.time, "sleep", waits.append)
    client, telemetry = FakeClient(failures=2), {}
    assert llm_client._create_with_backoff(client, telemetry=telemetry, model="m") == {"answer": "m"}
    assert client.chat.completions.calls == 3
    assert waits == [5, 10]                    # exponential back-off
    assert telemetry["retries"] == 2


def test_backoff_gives_up_after_the_last_attempt(monkeypatch):
    monkeypatch.setattr(llm_client.time, "sleep", lambda seconds: None)
    with pytest.raises(openai.RateLimitError):
        llm_client._create_with_backoff(FakeClient(failures=10), attempts=3, model="m")
