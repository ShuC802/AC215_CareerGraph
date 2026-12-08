"""The default union parser through the real harness: MS2 rules + classifier rescue."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from careergraph_jobs.parse_contract import ParseConfig  # noqa: E402
from careergraph_jobs.parse_storage import ParseStore  # noqa: E402
from careergraph_jobs.prepared_parsing import parse_prepared_run  # noqa: E402
from test_classifier import endpoint as classifier_endpoint  # noqa: E402
from test_prepared_parsing import setup_queue  # noqa: E402

TEXT = ("What you'll do\nBuild dashboards with Python for partner teams\n"
        "Requirements\nProficiency in SQL\n")


@contextmanager
def ms2_llm():
    """OpenAI-compatible fake that answers the MS2 clause-classification prompt."""
    state = {"calls": 0, "clauses": []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            clauses = json.loads(body["messages"][1]["content"])["clauses"]
            state["calls"] += 1
            state["clauses"].extend(c["text"] for c in clauses)
            items = [{"clause_id": c["clause_id"],
                      "parts": [{"quote": c["text"], "priority": "required", "kind": "capability"}]
                      if "Python" in c["text"] else []} for c in clauses]
            raw = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "m",
                              "choices": [{"index": 0, "finish_reason": "stop", "message": {
                                  "role": "assistant", "content": json.dumps({"items": items})}}]}).encode()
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


def run(tmp_path, monkeypatch, parser, score=None):
    store = ParseStore(str(tmp_path))
    setup_queue(store, text=TEXT)
    with ms2_llm() as llm:
        monkeypatch.setenv("OPENAI_BASE_URL", llm["url"])
        monkeypatch.setenv("OPENAI_API_KEY", "fixture-only")
        if parser == "ms2":
            summary = parse_prepared_run(store, ParseConfig(model="fixture-llm", parser="ms2"))
        else:
            with classifier_endpoint(score=score) as service:
                summary = parse_prepared_run(store, ParseConfig(model="fixture-llm", classifier_url=service["url"]))
    status = store.read_json(summary["statuses_key"])[0]
    result = store.read_json(status["result_key"])
    trace = store.read_json(status["attempt_key"] + "/selection.json")
    return summary, status, result, trace, llm


def test_classifier_rescues_an_ignored_line_and_keeps_every_rule_line(tmp_path, monkeypatch):
    summary, status, result, trace, llm = run(tmp_path, monkeypatch, "union", score=0.99)
    quotes = [r["source_quote"] for r in result["requirements"]]
    assert "Proficiency in SQL" in quotes  # rule line kept
    assert "Build dashboards with Python for partner teams" in quotes  # rescued, then accepted by the LLM
    assert status["format"] == "jd_requirements" and status["result_key"].endswith("/result.json")
    cells = {row["text"]: row["cell"] for row in trace["lines"]}
    assert cells["Build dashboards with Python for partner teams"] == "rescued"
    assert cells["Proficiency in SQL"] == "both"
    assert summary["counts"]["parsed"] == 1 and summary["quality"]["status"] == "healthy"


def test_ms2_baseline_and_low_scores_produce_the_same_requirements(tmp_path, monkeypatch):
    _, ms2_status, ms2, ms2_trace, ms2_llm_state = run(tmp_path / "a", monkeypatch, "ms2")
    _, _, low, low_trace, _ = run(tmp_path / "b", monkeypatch, "union", score=0.001)
    assert ms2_status["classifier_model"] == "no-classifier"
    assert [r["source_quote"] for r in ms2["requirements"]] == [r["source_quote"] for r in low["requirements"]]
    assert "Build dashboards with Python for partner teams" not in ms2_llm_state["clauses"]
    assert all(row["score"] is None for row in ms2_trace["lines"])
    assert {row["cell"] for row in low_trace["lines"]} <= {"rule_only", "neither"}
