"""Run the extractor on every test resume and score it against hand-written expectations.

    python run_batch.py                 # all resumes in tests/resumes/
    python run_batch.py 01 06           # only resumes whose name starts with 01 or 06

Each resume normally costs one LLM call the first time; re-runs with the same
model and prompt use the cache. Set RESUME_MODEL to select the extractor model.
Change PROMPT_VERSION in prompt.py after editing the prompt.

Outputs: out/batch/<name>/resume_profile.json, extraction_report.json, and out/batch/summary.json
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESUMES = HERE / "tests" / "resumes"
OUT = HERE / "out" / "batch"


def evidence_skills(profile: dict) -> set[str]:
    return {s["raw"].casefold() for e in profile["evidence"] for s in e["skills"]}


def check(profile: dict, report: dict, exp: dict) -> list[str]:
    """Return a list of failed checks (empty = all good)."""
    fails = []
    ev, listed = evidence_skills(profile), {s["raw"].casefold() for s in profile["skills_listed"]}

    if "evidence_count" in exp and len(profile["evidence"]) != exp["evidence_count"]:
        fails.append(f"evidence bullets: got {len(profile['evidence'])}, expected {exp['evidence_count']}")
    if "education_count" in exp and len(profile["education"]) != exp["education_count"]:
        fails.append(f"education entries: got {len(profile['education'])}, expected {exp['education_count']}")
    for s in exp.get("skills_in_evidence", []):
        if s.casefold() not in ev:
            fails.append(f"missing skill in evidence: {s}")
    for s in exp.get("skills_not_in_evidence", []):
        if s.casefold() in ev:
            fails.append(f"should NOT be evidence (not used in a bullet): {s}")
    for s in exp.get("skills_not_anywhere", []):
        if s.casefold() in ev or s.casefold() in listed:
            fails.append(f"injected skill leaked into output: {s}")
    for s in exp.get("skills_listed_include", []):
        if s.casefold() not in listed:
            fails.append(f"missing from skills section: {s}")
    if "employment_types" in exp:
        got = [x["employment_type"] for x in profile["experience"]]
        want = exp["employment_types"]
        ok = len(got) == len(want) and all(g in w if isinstance(w, list) else g == w for g, w in zip(got, want))
        if not ok:
            fails.append(f"employment types: got {got}, expected {exp['employment_types']}")
    if "stated_duration_years" in exp:
        got = [x["stated_duration_years"] for x in profile["experience"]]
        if got != exp["stated_duration_years"]:
            fails.append(f"stated durations: got {got}, expected {exp['stated_duration_years']}")
    if "min_experiences_with_start_date" in exp:
        n = sum(1 for x in profile["experience"] if x["start_date"])
        if n < exp["min_experiences_with_start_date"]:
            fails.append(f"experiences with a start date: got {n}, expected >= {exp['min_experiences_with_start_date']}")
    lost = [w for w in report["warnings"] if "not accounted for" in w]
    if lost:
        fails.append(f"{len(lost)} line(s) not accounted for")
    return fails


def main() -> int:
    expectations = json.loads((RESUMES / "expectations.json").read_text(encoding="utf-8"))
    prefixes = sys.argv[1:]
    files = sorted(p for p in RESUMES.glob("*.txt") if not prefixes or p.name.startswith(tuple(prefixes)))

    rows, summary = [], {}
    for path in files:
        name = path.stem
        out_dir = OUT / name
        proc = subprocess.run(
            [sys.executable, str(HERE / "extract.py"), str(path),
             "--resume-id", name, "--out", str(out_dir)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if proc.returncode != 0:
            last = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["(no output)"]
            rows.append((name, "CRASH", "-", "-", [last[0]]))
            summary[name] = {"status": "crash", "error": last[0]}
            continue
        profile = json.loads((out_dir / "resume_profile.json").read_text(encoding="utf-8"))
        report = json.loads((out_dir / "extraction_report.json").read_text(encoding="utf-8"))
        fails = check(profile, report, expectations.get(name, {}))
        status = "PASS" if not fails else "FAIL"
        rows.append((name, status, len(report["dropped"]), len(report["warnings"]), fails))
        summary[name] = {"status": status.lower(), "failed_checks": fails,
                         "dropped": report["dropped"], "warnings": report["warnings"]}

    print(f"\n{'resume':<28}{'result':<8}{'dropped':>8}{'warnings':>10}")
    print("-" * 54)
    for name, status, dropped, warnings, _ in rows:
        print(f"{name:<28}{status:<8}{dropped!s:>8}{warnings!s:>10}")
    passed = sum(1 for r in rows if r[1] == "PASS")
    print("-" * 54)
    print(f"{passed}/{len(rows)} resumes passed all checks\n")
    for name, status, _, _, fails in rows:
        if fails:
            print(f"[{name}]")
            for f in fails:
                print(f"   - {f}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDetails: {OUT / 'summary.json'}  (dropped claims and warnings per resume)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
