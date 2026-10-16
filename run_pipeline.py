"""Run the current CLI pipeline for one resume and one set of preferences.

The default processes one JD. Pass --all only after reviewing sample quality.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def run(uv: str, project: str, script: str, *args: str) -> None:
    command = [
        uv, "run", "--cache-dir", str(ROOT / "out" / ".uv-cache"),
        "--project", str(ROOT / "src" / project), str(ROOT / "src" / project / script),
        *args,
    ]
    print(f"\n== {project}: {script} ==", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, required=True, help="one PDF, DOCX, or TXT resume")
    parser.add_argument("--preferences", type=Path, required=True, help="one preferences JSON file")
    parser.add_argument("--all", action="store_true", help="parse and match all 239 jobs")
    args = parser.parse_args()

    uv = shutil.which("uv")
    if uv is None:
        parser.error("uv is required on PATH")
    if not (ROOT / ".env").is_file():
        parser.error("create .env from .env.example first")
    resume = args.resume.resolve()
    preferences = args.preferences.resolve()
    for path in (resume, preferences):
        if not path.is_file():
            parser.error(f"missing input: {path}")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = ROOT / "out" / f"pipeline-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    jd = run_dir / "jd_requirements.jsonl"
    profile_dir = run_dir / "resume"
    matches_dir = run_dir / "matches"
    report = run_dir / "report.json"
    jobs = ROOT / "data" / "jobs" / "job.json"

    jd_args = ["--input", str(jobs), "--output", str(jd),
               "--db", str(ROOT / "out" / "careergraph.sqlite")]
    if not args.all:
        jd_args.extend(["--limit", "1"])
    run(uv, "jd-parser", "parse_jobs.py", *jd_args)
    run(uv, "resume-extractor", "extract.py", str(resume), "--out", str(profile_dir))
    run(uv, "matcher", "match.py", "--resume", str(profile_dir / "resume_profile.json"),
        "--preferences", str(preferences), "--jobs", str(jobs), "--jd", str(jd),
        "--out", str(matches_dir))
    run(uv, "recommender", "report.py", "--resume", str(profile_dir / "resume_profile.json"),
        "--matches", str(matches_dir), "--jd", str(jd), "--out", str(report))
    print(f"\nPipeline complete: {report}", flush=True)


if __name__ == "__main__":
    main()
