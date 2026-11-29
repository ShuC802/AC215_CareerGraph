"""Actual OpenAI HTTP transport, bounded retries and durable responses."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from careergraph_jobs.parse_storage import ParseStore  # noqa: E402
from careergraph_jobs.prepared_parsing import ParsingDegraded, parse_prepared_run  # noqa: E402
from test_prepared_parsing import config, endpoint, setup_queue  # noqa: E402

QUOTE = "Build dashboards with Python for partner teams"
VALID = "valid ms2 response"


@contextmanager
def llm_endpoint(actions):
    state = {"calls": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            action = actions[min(state["calls"], len(actions) - 1)]
            state["calls"] += 1
            code = action if isinstance(action, int) else 200
            if action == VALID:
                clauses = json.loads(body["messages"][1]["content"])["clauses"]
                action = json.dumps({"items": [{"clause_id": clause["clause_id"], "parts": [
                    {"quote": clause["text"], "priority": "required", "kind": "capability"}]}
                    for clause in clauses]})
            data = {"error": {"message": "fixture failure"}} if code != 200 else {
                "id": "chatcmpl-fixture", "object": "chat.completion", "created": 0, "model": "fixture-llm",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": action}}]}
            raw = json.dumps(data).encode()
            self.send_response(code)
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


@pytest.mark.parametrize("actions,expected_calls,success", [
    ([429, VALID], 2, True),
    ([503, 503, 503], 3, False),
    ([400], 1, False),
    (["not JSON"], 1, False),
])
def test_real_llm_transport_retries_and_records_failures(tmp_path, monkeypatch, actions, expected_calls, success):
    store = ParseStore(str(tmp_path))
    setup_queue(store, text="What you'll do\n" + QUOTE)
    with llm_endpoint(actions) as llm, endpoint() as classifier:
        monkeypatch.setenv("OPENAI_BASE_URL", llm["url"])
        monkeypatch.setenv("OPENAI_API_KEY", "fixture-only")
        cfg = config(classifier)
        if success:
            summary = parse_prepared_run(store, cfg)
            assert summary["counts"]["parsed"] == 1
        else:
            with pytest.raises(ParsingDegraded) as error:
                parse_prepared_run(store, cfg)
            summary = error.value.summary
        assert llm["calls"] == summary["llm_calls"] == expected_calls
        status = store.read_json(summary["statuses_key"])[0]
        files = store.list_keys(status["attempt_key"] + "/llm")
        assert len([key for key in files if key.endswith("_request.json")]) == expected_calls
        assert len([key for key in files if key.endswith(("_response.json", "_error.json"))]) == expected_calls
        if not success:
            assert status["stage"] == "llm"
