"""Recommendation reports for all 13 test resumes x 5 labeled jobs.

    uv run run_fixtures.py                 # uses the matcher's live results in ../matcher/out/fixtures if present
    uv run run_fixtures.py --offline       # re-runs the matcher without the LLM (LLM requirements -> uncertain)

Writes out/<resume>.json and prints a short summary per resume. Exit code 1 if any check fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from recommender import REPO, build_report  # noqa: E402
from report import print_report  # noqa: E402

import match as M  # noqa: E402  (src/matcher is on sys.path via recommender)

LABELS = REPO / "data" / "labels" / "jd_requirements"
PROFILES = REPO / "src" / "matcher" / "tests" / "profiles"
LIVE = REPO / "src" / "matcher" / "out" / "fixtures"
AS_OF = date(2026, 10, 15)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--out", type=Path, default=HERE / "out")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    jobs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(LABELS.glob("*.json"))}
    resumes = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(PROFILES.glob("*.json"))}
    use_live = not args.offline and LIVE.exists()
    print(f"match results: {'live LLM run in ' + str(LIVE) if use_live else 'offline matcher (LLM requirements -> uncertain)'}")
    norm = M.Normalizer()
    args.out.mkdir(parents=True, exist_ok=True)
    failures = 0
    for rn, resume in resumes.items():
        pairs = []
        for jn, jd in jobs.items():
            live = LIVE / rn / f"{jn}.json"
            if use_live and live.exists():
                match = json.loads(live.read_text(encoding="utf-8"))
            else:
                match, _ = M.match_one(resume, jd, normalizer=norm, as_of=AS_OF, judge_call=M.offline_judge, model="")
            pairs.append((match, jd))
        report, problems = build_report(resume, pairs, normalizer=norm)
        if problems:
            failures += 1
            print(f"[{rn}] PROBLEMS: {problems}")
            continue
        (args.out / f"{rn}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        if not args.quiet:
            print_report(report, top=2)
    print(f"\n{len(resumes) - failures}/{len(resumes)} reports passed all checks -> {args.out}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
