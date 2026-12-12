"""The two command-line tools around the recommender, run in this process so coverage counts them.

report.py is what the API runs as a subprocess for every request (stage "recommendation"), so a
broken argument or output path here breaks every run. run_fixtures.py is the regression check
over all 13 test resumes x 5 hand-labeled jobs.
"""

import json
import sys
from datetime import date
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import recommender as R  # noqa: E402
import report  # noqa: E402
import run_fixtures  # noqa: E402
import match as M  # noqa: E402  (src/matcher, put on sys.path by recommender)

PROFILES = R.REPO / "src" / "matcher" / "tests" / "profiles"
LABELS = R.REPO / "data" / "labels" / "jd_requirements"


def run(module, monkeypatch, *args: str) -> int:
    monkeypatch.setattr(sys, "argv", [module.__file__, *args])
    return module.main()


@pytest.fixture
def match_folder(tmp_path):
    """Matcher output for one resume and every labeled job, made offline like the API's offline mode."""
    resume = json.loads(next(iter(sorted(PROFILES.glob("*.json")))).read_text(encoding="utf-8"))
    folder = tmp_path / "matches"
    folder.mkdir()
    jds = sorted(LABELS.glob("*.json"))
    for path in jds:
        jd = json.loads(path.read_text(encoding="utf-8"))
        result, _ = M.match_one(resume, jd, normalizer=M.Normalizer(), as_of=date(2026, 10, 15),
                                judge_call=M.offline_judge, model="")
        (folder / f"{path.stem}.json").write_text(json.dumps(result), encoding="utf-8")
    (folder / "ranking.json").write_text("[]", encoding="utf-8")      # match.py writes this too; must be skipped
    resume_path = tmp_path / "resume_profile.json"
    resume_path.write_text(json.dumps(resume), encoding="utf-8")
    return resume_path, folder, len(jds)


def test_report_writes_a_ranked_report_for_every_matched_job(match_folder, tmp_path, monkeypatch, capsys):
    resume_path, folder, job_count = match_folder
    out = tmp_path / "out" / "report.json"
    assert run(report, monkeypatch, "--resume", str(resume_path), "--matches", str(folder),
               "--jd", str(LABELS), "--out", str(out)) == 0

    result = json.loads(out.read_text(encoding="utf-8"))
    assert len(result["jobs"]) == job_count
    assert [job["rank"] for job in result["jobs"]] == list(range(1, job_count + 1))
    for job in result["jobs"]:
        assert job["action"] in {"apply", "reframe", "build", "needs_review"}
        assert job["required_coverage"] is None or 0 <= job["required_coverage"] <= 1
    printed = capsys.readouterr().out
    assert f"Report: {out}" in printed and result["resume_id"] in printed


def test_report_reads_requirements_from_a_jsonl_file(match_folder, tmp_path, monkeypatch):
    resume_path, folder, job_count = match_folder
    jsonl = tmp_path / "jds.jsonl"
    jsonl.write_text("\n".join(p.read_text(encoding="utf-8").replace("\n", " ")
                               for p in sorted(LABELS.glob("*.json"))) + "\n", encoding="utf-8")
    out = tmp_path / "report.json"
    assert run(report, monkeypatch, "--resume", str(resume_path), "--matches", str(folder),
               "--jd", str(jsonl), "--out", str(out)) == 0
    assert len(json.loads(out.read_text(encoding="utf-8"))["jobs"]) == job_count


def test_report_stops_when_a_matched_job_has_no_requirements(match_folder, tmp_path, monkeypatch):
    resume_path, folder, _ = match_folder
    one_jd = next(iter(sorted(LABELS.glob("*.json"))))
    with pytest.raises(SystemExit, match="No jd_requirements for"):
        run(report, monkeypatch, "--resume", str(resume_path), "--matches", str(folder),
            "--jd", str(one_jd), "--out", str(tmp_path / "report.json"))
    assert not (tmp_path / "report.json").exists()


def test_report_refuses_match_results_that_contradict_the_requirements(match_folder, tmp_path, monkeypatch, capsys):
    resume_path, folder, _ = match_folder
    first = sorted(folder.glob("*.json"))[0]
    broken = json.loads(first.read_text(encoding="utf-8"))
    broken["results"] = broken["results"][1:]                   # one requirement has no result
    first.write_text(json.dumps(broken), encoding="utf-8")
    out = tmp_path / "report.json"
    assert run(report, monkeypatch, "--resume", str(resume_path), "--matches", str(folder),
               "--jd", str(LABELS), "--out", str(out)) == 1
    assert "PROBLEMS" in capsys.readouterr().out
    assert not out.exists()


def test_all_fixture_resumes_get_a_valid_report(tmp_path, monkeypatch):
    assert run(run_fixtures, monkeypatch, "--offline", "--quiet", "--out", str(tmp_path)) == 0
    written = sorted(path.stem for path in tmp_path.glob("*.json"))
    assert written == sorted(path.stem for path in PROFILES.glob("*.json"))
