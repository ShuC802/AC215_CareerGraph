"""Run every test resume against every hand-labeled job and check the results.

    python run_fixtures.py --offline          # no LLM: checks code-routed results only (fast, free)
    python run_fixtures.py                    # live LLM judge (needs OPENAI_BASE_URL / OPENAI_MODEL)

Prints an action matrix (resume x job), checks tests/expectations.json, runs validate_match on
every result, and writes all match results to out/fixtures/<resume>/<job>.json for review.
Exit code 1 if any expectation or validation check fails.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import match as M  # noqa: E402

LABELS = M.REPO / "data" / "labels" / "jd_requirements"
PROFILES = HERE / "tests" / "profiles"
EXPECT = HERE / "tests" / "expectations.json"


def check_expectations(name_resume: str, name_job: str, match: dict, expected: dict) -> list[str]:
    got = {r["requirement_id"]: r for r in match["results"]}
    problems = []
    for rid, want in expected.items():
        if rid == "_action":
            if match["recommendation"]["action"] != want:
                problems.append(f"action {match['recommendation']['action']} != expected {want}")
            continue
        want = want if isinstance(want, dict) else {"status": want}
        r = got.get(rid)
        if r is None:
            problems.append(f"{rid}: missing")
            continue
        if r["status"] != want["status"]:
            problems.append(f"{rid}: {r['status']} != expected {want['status']}  ({r['reason']})")
        if "evidence_ids" in want and r["evidence_ids"] != want["evidence_ids"]:
            problems.append(f"{rid}: evidence {r['evidence_ids']} != expected {want['evidence_ids']}")
    return [f"{name_resume} x {name_job}: {p}" for p in problems]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true", help="skip the LLM judge (LLM-routed -> uncertain)")
    ap.add_argument("--out", type=Path, default=HERE / "out" / "fixtures")
    ap.add_argument("--workers", type=int, default=2, help="parallel LLM calls (Vertex throttles above ~2-4)")
    args = ap.parse_args()

    expectations = json.loads(EXPECT.read_text(encoding="utf-8"))
    as_of = date.fromisoformat(expectations["_as_of"])
    model = os.environ.get("OPENAI_MODEL", "")
    if not args.offline and not model:
        sys.exit("Set OPENAI_BASE_URL / OPENAI_MODEL, or pass --offline.")
    normalizer = M.Normalizer()
    judge_call = M.make_judge_call(None, offline=args.offline)

    jobs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(LABELS.glob("*.json"))}
    resumes = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(PROFILES.glob("*.json"))}
    pairs = [(r, j) for r in resumes for j in jobs]

    def run(pair):
        rn, jn = pair
        match, notes = M.match_one(resumes[rn], jobs[jn], normalizer=normalizer, as_of=as_of,
                                   judge_call=judge_call, model=model)
        return rn, jn, match, notes, M.validate_match(match, jobs[jn], resumes[rn])

    outputs = M.run_parallel(run, pairs, args.workers)

    failures, judge_notes = [], []
    actions: dict[tuple[str, str], str] = {}
    for rn, jn, match, notes, problems in outputs:
        d = args.out / rn
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{jn}.json").write_text(json.dumps(match, indent=2, ensure_ascii=False), encoding="utf-8")
        actions[(rn, jn)] = match["recommendation"]["action"]
        failures += [f"{rn} x {jn}: VALIDATION {p}" for p in problems]
        failures += check_expectations(rn, jn, match, expectations.get(rn, {}).get(jn, {}))
        judge_notes += [f"{rn} x {jn}: {n}" for n in notes]

    short = {j: j[:14] for j in jobs}
    print(f"{'resume':<26}" + "".join(f"{short[j]:<16}" for j in jobs))
    for rn in resumes:
        print(f"{rn:<26}" + "".join(f"{actions[(rn, j)]:<16}" for j in jobs))
    if judge_notes:
        print(f"\nJudge notes ({len(judge_notes)}):")
        for n in judge_notes:
            print("  " + n)
    checked = sum(len([k for k in v if not k.startswith('_')]) for r, jobs_ in expectations.items()
                  if not r.startswith("_") and isinstance(jobs_, dict) for v in jobs_.values())
    print(f"\n{len(outputs)} match results, {checked} expected values checked, {len(failures)} failures.")
    for f in failures:
        print("  FAIL " + f)
    print(f"Results written to {args.out}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
