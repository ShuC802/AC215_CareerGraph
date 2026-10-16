"""Quick health check for the LLM connection, in two steps, so you can see WHICH step hangs.

    cd src/matcher            (any folder with a uv project works)
    uv run --project . ../../shared/check_vertex.py

Step 1: get a Google access token from gcloud application-default credentials (local, ~1 s).
Step 2: send a tiny request to the model (normally 1-3 s).
"""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_client  # noqa: E402

base_url, model = os.environ.get("OPENAI_BASE_URL", ""), os.environ.get("OPENAI_MODEL", "")
if not base_url or not model:
    sys.exit("OPENAI_BASE_URL / OPENAI_MODEL are not set in this terminal.")

print("step 1: getting a Google access token ...", flush=True)
t = time.time()
token = llm_client._vertex_token()
print(f"  ok in {time.time() - t:.1f} s", flush=True)

print("step 2: sending a tiny request to the model (30 s limit) ...", flush=True)
from openai import OpenAI  # noqa: E402

t = time.time()
client = OpenAI(api_key=token, base_url=base_url, timeout=30, max_retries=0)
resp = client.chat.completions.create(model=model, max_tokens=200,
                                      messages=[{"role": "user", "content": "Reply with the word: hello"}])
print(f"  ok in {time.time() - t:.1f} s: {resp.choices[0].message.content!r}")
print("Vertex is reachable and answering.")
