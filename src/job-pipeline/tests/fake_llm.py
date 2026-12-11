"""OpenAI-compatible fake for the two v6 prompts (middle band, parser), recording every call.

Middle band: a marked line is S when it names Python or SQL, otherwise nothing.
Parser: skills = the known names in the line, more = false, priority = "required",
G lines that say "Bachelor" get a bachelor path (with the years if a number is given).
"""
from __future__ import annotations

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
import threading

KNOWN = ("Python", "SQL", "Spark", "dashboards")


def _select(user: str) -> dict:
    out = []
    for m in re.finditer(r"^\*(\d+): \[[^\]]*\] (.*)$", user, re.M):
        n, text = int(m.group(1)), m.group(2)
        names = [k for k in KNOWN if k in text]
        out.append({"n": n, "S": [text] if names else []})
    return {"lines": out}


def _parse(user: str) -> dict:
    out = []
    for m in re.finditer(r"^(\d+): .*? \| ([GS]+) \| (.*?)(?: \| priority: \?)?$", user, re.M):
        n, labels, text = int(m.group(1)), m.group(2), m.group(3)
        item = {"n": n}
        if "S" in labels:
            item.update(skills=[k for k in KNOWN if k in text], more=False, priority="required")
        if "G" in labels:
            years = re.search(r"(\d+)\+? years", text)
            item["paths"] = ([{"degree": "bachelor", "min_years": int(years.group(1)) if years else None}]
                             if "Bachelor" in text else [])
        out.append(item)
    return {"lines": out}


@contextmanager
def v6_llm(fail_with: int | None = None):
    state = {"calls": [], "url": None}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            user = body["messages"][1]["content"]
            kind = "select" if "Answer only for lines marked with *" in user else "parser"
            state["calls"].append({"kind": kind, "effort": body.get("reasoning_effort"), "user": user})
            if fail_with:
                raw = json.dumps({"error": {"message": "fixture failure"}}).encode()
                self.send_response(fail_with)
            else:
                answer = _select(user) if kind == "select" else _parse(user)
                raw = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "m",
                                  "choices": [{"index": 0, "finish_reason": "stop", "message": {
                                      "role": "assistant", "content": json.dumps(answer)}}]}).encode()
                self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{server.server_port}/v1"
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
