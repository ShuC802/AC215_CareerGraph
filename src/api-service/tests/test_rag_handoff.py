"""Real pgvector -> unchanged shortlist -> complete matcher/report handoff, no cloud calls."""

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src/retrieval"))
import chunk_store  # noqa: E402
import retrieve  # noqa: E402
# Re-export the isolated-schema fixture from test_chunk_store so pytest can find it here.
from test_chunk_store import database  # noqa: E402, F401


def test_real_snapshot_rag_handoff(database, monkeypatch, tmp_path):  # noqa: F811
    url, _ = database
    monkeypatch.delenv("RETRIEVAL_DATABASE_URL", raising=False)
    profile_path = REPO / "src/matcher/tests/profiles/09_ms_stats_student.json"
    resume = json.loads(profile_path.read_text(encoding="utf-8"))
    preferences = {"role_families": ["DS"], "levels": ["intern", "campus", "new_grad"]}
    query_vector = [1.0] + [0.0] * 767
    monkeypatch.setattr(retrieve, "project_id", lambda: "offline-test")
    calls = []
    monkeypatch.setattr(retrieve, "embed", lambda *args: (
        calls.append(args) or query_vector, {"seconds": 0}))
    baseline = retrieve.shortlist(resume, preferences)
    jobs, jds = retrieve.load_catalog()
    selected = [job for job in jobs if job["job_id"] in baseline["job_ids"]]
    # Deterministic vectors test integration, not semantic relevance or quality.
    prepared = chunk_store.prepare(url, selected, lambda *_: query_vector)
    assert prepared["embedded"] >= len(selected)
    calls.clear()
    result = retrieve.shortlist(resume, preferences, database_url=url)
    context = result.pop("context")
    assert result == baseline
    assert len(calls) == 1
    assert {chunk["job_id"] for chunk in context["chunks"]} == set(baseline["job_ids"])

    context_path = tmp_path / "context.json"
    context_path.write_text(json.dumps(context))
    preferences_path = tmp_path / "preferences.json"
    preferences_path.write_text(json.dumps(preferences))
    jd_path = tmp_path / "shortlist.jsonl"
    jd_path.write_text("\n".join(json.dumps(jds[job["job_id"]]) for job in selected) + "\n")
    match_dir = tmp_path / "matches"
    completed = subprocess.run([
        sys.executable, str(REPO / "src/matcher/match.py"),
        "--resume", str(profile_path), "--preferences", str(preferences_path),
        "--jobs", str(retrieve.JOBS), "--jd", str(jd_path), "--context", str(context_path),
        "--out", str(match_dir), "--offline"], capture_output=True, text=True, cwd=REPO)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    matches = [json.loads(path.read_text(encoding="utf-8")) for path in match_dir.glob("*.json")
               if path.name != "ranking.json"]
    assert {match["job_id"] for match in matches} == set(baseline["job_ids"])
    for match in matches:
        assert {row["requirement_id"] for row in match["results"]} == {
            req["id"] for req in jds[match["job_id"]]["requirements"]}
    report_path = tmp_path / "report.json"
    report = subprocess.run([
        sys.executable, str(REPO / "src/recommender/report.py"), "--resume", str(profile_path),
        "--matches", str(match_dir), "--jd", str(jd_path), "--out", str(report_path)],
        capture_output=True, text=True, cwd=REPO)
    assert report.returncode == 0, report.stdout + report.stderr
    assert len(json.loads(report_path.read_text(encoding="utf-8"))["jobs"]) == len(selected)
