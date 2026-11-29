"""Admission is one decision per line: rules keep, classifier may only rescue."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "schemas"), str(ROOT / "src/jd-parser")]
from clause_router import route  # noqa: E402
from union_parser import parse_union  # noqa: E402

TEXT = ("What you'll do\nBuild dashboards with Python\nRequirements\nProficiency in SQL\n"
        "We are an equal opportunity employer.")


def predictions(text, score):
    rows = [{"line_no": n, "text": line.strip(), "score": score}
            for n, line in enumerate(text.splitlines(), 1) if line.strip()]
    return {"model": "fixture", "lines": rows}


class Client:
    def __init__(self):
        self.models, self.seen = self, []

    def generate_content(self, *, model, contents, config):
        clauses = json.loads(contents)["clauses"]
        self.seen.extend(c["text"] for c in clauses)
        return SimpleNamespace(text=json.dumps({"items": [{"clause_id": c["clause_id"], "parts": []} for c in clauses]}))


def test_router_without_rescue_is_unchanged_and_records_each_line():
    routed = route(TEXT)
    assert routed.rescued == []
    assert routed.decisions[1] == ("ignored", "heading")
    assert routed.decisions[2][0] == "ignored"
    assert routed.decisions[4][0] == "kept"


def test_rescue_never_touches_headings_or_non_rescuable_reasons():
    routed = route(TEXT, rescue=lambda n, reason: True)
    assert routed.decisions[1] == ("ignored", "heading")
    assert routed.decisions[2][0] == "rescued"
    assert routed.decisions[4][0] == "kept"


def test_parse_union_sends_only_rescued_lines_to_the_model_and_traces_cells():
    client = Client()
    job = SimpleNamespace(job_id="t:1", snapshot_id="s", description_text=TEXT)
    result, trace = parse_union(job, client, model="m", predictions=predictions(TEXT, 0.9))
    assert "Build dashboards with Python" in client.seen
    cells = {row["line_no"]: row["cell"] for row in trace}
    assert cells[2] == "rescued" and cells[4] == "both"
    assert cells[5] == "classifier_only_not_rescuable"  # boilerplate is not rescuable by default
    baseline, base_trace = parse_union(job, Client(), model="m", predictions=None)
    assert [r.source_quote for r in baseline.requirements] == [r.source_quote for r in result.requirements]
    assert {row["cell"] for row in base_trace} <= {"rule_only", "neither"}
