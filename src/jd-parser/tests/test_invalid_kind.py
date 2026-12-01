"""An invalid part kind must not discard other requirements from the same JD."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "schemas"), str(REPO / "src/jd-parser")]
from jd_parser import parse_job  # noqa: E402


def test_invalid_kind_part_is_ignored_without_losing_valid_part():
    text = "Experience with SQL and strong analytical judgment."
    response = {"items": [{"clause_id": "C1", "parts": [
        {"quote": "Experience with SQL", "priority": "required", "kind": "unknown_kind"},
        {"quote": "strong analytical judgment", "priority": "required", "kind": "capability"},
    ]}]}

    class Client:
        models = SimpleNamespace(generate_content=lambda **_: SimpleNamespace(text=json.dumps(response)))

    notes = []
    job = SimpleNamespace(job_id="test-invalid-kind", snapshot_id="snap_2026-11-29",
                          description_text=text)
    result = parse_job(job, Client(), model="test-model",
                       on_note=lambda event, **details: notes.append((event, details)))

    assert [(r.kind, r.source_quote) for r in result.requirements] == [
        ("capability", "strong analytical judgment")]
    assert ("invalid_kind_part_ignored", {"clause_id": "C1", "raw_kind": "unknown_kind"}) in notes


def _parse(text, parts):
    response = {"items": [{"clause_id": "C1", "parts": parts}]}

    class Client:
        models = SimpleNamespace(generate_content=lambda **_: SimpleNamespace(text=json.dumps(response)))

    notes = []
    job = SimpleNamespace(job_id="t", snapshot_id="snap_2026-11-29", description_text=text)
    result = parse_job(job, Client(), model="m", on_note=lambda event, **d: notes.append((event, d)))
    return result, notes


def test_ungrounded_quote_part_is_ignored_without_losing_valid_part():
    text = "Experience with SQL and strong analytical judgment."
    result, notes = _parse(text, [
        {"quote": "Experience with PostgreSQL", "priority": "required", "kind": "capability"},
        {"quote": "strong analytical judgment", "priority": "required", "kind": "capability"}])
    assert [r.source_quote for r in result.requirements] == ["strong analytical judgment"]
    assert notes[0][0] == "ungrounded_quote_part_ignored" and notes[0][1]["clause_id"] == "C1"


def test_invalid_priority_part_is_ignored_without_losing_valid_part():
    text = "Experience with SQL and strong analytical judgment."
    result, notes = _parse(text, [
        {"quote": "Experience with SQL", "priority": "nice to have", "kind": "capability"},
        {"quote": "strong analytical judgment", "priority": "required", "kind": "capability"}])
    assert [r.source_quote for r in result.requirements] == ["strong analytical judgment"]
    assert ("invalid_priority_part_ignored", {"clause_id": "C1", "raw_priority": "nice to have"}) in notes
