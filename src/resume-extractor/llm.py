"""LLM call with a disk cache, so re-running the pipeline does not pay twice for the same resume.

Works with any server that speaks the OpenAI chat-completions format. Pick one with env vars:

  Local open model (Ollama, free, nothing leaves your laptop):
      OPENAI_BASE_URL=http://localhost:11434/v1  OPENAI_API_KEY=ollama  OPENAI_MODEL=<model you pulled>
  Hosted open model (Together, Groq, Fireworks, OpenRouter, ...):
      OPENAI_BASE_URL=<provider's OpenAI-compatible URL>  OPENAI_API_KEY=<provider token>  OPENAI_MODEL=<model name>
  Open model on Google Cloud (Vertex AI Model Garden, "MaaS"):
      OPENAI_BASE_URL=https://aiplatform.googleapis.com/v1/projects/<PROJECT_ID>/locations/global/endpoints/openapi
      OPENAI_MODEL=<model id from the model card, e.g. an openai/gpt-oss-... or qwen/... id>
      (no API key: the token comes from `gcloud auth application-default login`, refreshed automatically)
  OpenAI itself:
      OPENAI_API_KEY=<key>  OPENAI_MODEL=<model name>     (no base URL needed)

The openai package reads OPENAI_BASE_URL and OPENAI_API_KEY by itself.
JSON mode (response_format) is OFF by default: with gpt-oss on Vertex it made the model loop on
"jsoncjsonc..." until the token limit. The prompt asks for JSON and parse_json() extracts it.
Set LLM_JSON_MODE=1 to turn it on for models that handle it well.
LLM_MAX_TOKENS (default 8192) caps the answer length; reasoning models spend part of it thinking.
Set LLM_REASONING_EFFORT=low to make reasoning models (gpt-oss) think less and answer faster,
if your server supports the parameter.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

CACHE_DIR = Path(os.environ.get("LLM_CACHE_DIR", Path(__file__).parent / ".cache"))


def parse_json(text: str) -> dict:
    """Accept plain JSON, or JSON wrapped in ```json fences / extra words (smaller open models do this).
    Reasoning models (e.g. Qwen3) may put a <think>...</think> block first; drop it."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            raise
        return json.loads(match.group())


def _vertex_token() -> str:
    """Google Cloud access token (valid ~1 hour) from your gcloud login. Needs `pip install google-auth`."""
    import google.auth
    import google.auth.transport.requests

    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    creds.refresh(google.auth.transport.requests.Request())
    return creds.token


def call_json(messages: list[dict], model: str) -> dict:
    base_url = os.environ.get("OPENAI_BASE_URL", "")
    key = hashlib.sha256(json.dumps([base_url, model, messages], sort_keys=True).encode()).hexdigest()[:16]
    cached = CACHE_DIR / f"{key}.json"
    if cached.exists():
        return json.loads(cached.read_text())

    from openai import OpenAI  # imported here so offline runs don't need the package or a key

    client = OpenAI(api_key=_vertex_token(), timeout=300) if "aiplatform.googleapis.com" in base_url \
        else OpenAI(timeout=300)
    extra = {"response_format": {"type": "json_object"}} if os.environ.get("LLM_JSON_MODE", "0") == "1" else {}
    if os.environ.get("LLM_REASONING_EFFORT"):
        extra["reasoning_effort"] = os.environ["LLM_REASONING_EFFORT"]
    print(f"calling {model} ... (usually 20-90 s for a reasoning model; later runs use the cache)", flush=True)
    start = time.time()
    max_tokens = int(os.environ.get("LLM_MAX_TOKENS", "8192"))
    resp = client.chat.completions.create(model=model, messages=messages, temperature=0,
                                          max_tokens=max_tokens, **extra)
    usage = getattr(resp, "usage", None)
    print(f"LLM answered in {time.time() - start:.0f} s"
          + (f", {usage.prompt_tokens} prompt + {usage.completion_tokens} output tokens" if usage else ""), flush=True)
    choice = resp.choices[0]
    content = choice.message.content or ""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = CACHE_DIR / "last_raw_response.txt"
    raw_path.write_text(content, encoding="utf-8")
    if choice.finish_reason == "length":
        raise RuntimeError(f"The model hit the {max_tokens}-token limit before finishing its JSON. "
                           f"Raise LLM_MAX_TOKENS (e.g. 16000) or set LLM_REASONING_EFFORT=low. "
                           f"Partial answer saved to {raw_path}")
    try:
        data = parse_json(content)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"The model's answer is not valid JSON ({e}). Raw answer saved to {raw_path}") from e
    cached.write_text(json.dumps(data, indent=2))
    return data
