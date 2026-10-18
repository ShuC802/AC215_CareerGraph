"""Score the LLM judge against hand labels (tests/judge_gold.json).

    uv run run_fixtures.py            # first: a live run writes out/fixtures/<resume>/<job>.json
    uv run eval_judge.py              # then: compare those results with the hand labels

Metrics (final statuses, after code checks):
  strict    - the judge gave exactly the gold label
  lenient   - the judge gave the gold label or one listed in also_ok
  overclaim - the judge said MORE than any acceptable answer (e.g. supported when gold is partial).
              This is the worst error for users: it hides a gap.
  underclaim- the judge said LESS than any acceptable answer.
Writes out/judge_eval.json with every disagreement, for review.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
RANK = {"insufficient": 0, "partial": 1, "supported": 2}       # 'uncertain' has no rank


def compare(pred: str, gold: str, also_ok: list[str]) -> str:
    ok = [gold] + also_ok
    if pred == gold:
        return "strict"
    if pred in ok:
        return "lenient"
    ranked = [RANK[s] for s in ok if s in RANK]
    if pred in RANK and ranked:
        if RANK[pred] > max(ranked):
            return "overclaim"
        if RANK[pred] < min(ranked):
            return "underclaim"
    return "other"          # e.g. uncertain vs a definite answer


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=HERE / "out" / "fixtures")
    ap.add_argument("--gold", type=Path, default=HERE / "tests" / "judge_gold.json")
    args = ap.parse_args()

    gold = json.loads(args.gold.read_text(encoding="utf-8"))
    counts, confusion, rows, missing = Counter(), Counter(), [], []
    for resume, jobs in gold.items():
        if resume.startswith("_") or not isinstance(jobs, dict):
            continue
        for job, labels in jobs.items():
            path = args.results / resume / f"{job}.json"
            if not path.exists():
                missing.append(str(path))
                continue
            got = {r["requirement_id"]: r for r in json.loads(path.read_text(encoding="utf-8"))["results"]}
            for rid, lab in labels.items():
                r = got[rid]
                if r["method"] != "llm":
                    continue
                verdict = compare(r["status"], lab["gold"], lab["also_ok"])
                counts[verdict] += 1
                confusion[(lab["gold"], r["status"])] += 1
                if verdict not in ("strict",):
                    rows.append({"resume": resume, "job": job, "requirement_id": rid, "verdict": verdict,
                                 "gold": lab["gold"], "also_ok": lab["also_ok"], "judge": r["status"],
                                 "judge_evidence": r["evidence_ids"], "judge_reason": r["reason"],
                                 "label_why": lab["why"]})
    if missing:
        sys.exit("Missing results (run `uv run run_fixtures.py` first):\n  " + "\n  ".join(missing))

    n = sum(counts.values())
    pct = lambda k: f"{counts[k]:>3} ({counts[k] / n:.0%})"  # noqa: E731
    print(f"LLM judgments scored: {n}   (gold reviewed by: {gold.get('reviewed_by') or 'NOT YET REVIEWED'})")
    print(f"  strict match   {pct('strict')}")
    print(f"  lenient match  {counts['strict'] + counts['lenient']:>3} "
          f"({(counts['strict'] + counts['lenient']) / n:.0%})")
    print(f"  overclaim      {pct('overclaim')}   <- judge said more than the resume shows")
    print(f"  underclaim     {pct('underclaim')}")
    print(f"  other          {pct('other')}   <- uncertain vs a definite answer")

    states = ["supported", "partial", "insufficient", "uncertain"]
    print("\nConfusion (rows = gold, columns = judge):")
    print(" " * 14 + "".join(f"{s[:11]:>12}" for s in states))
    for g in states:
        print(f"{g:<14}" + "".join(f"{confusion[(g, p)]:>12}" for p in states))

    print("\nDisagreements (not strict):")
    for x in rows:
        print(f"  [{x['verdict']:<10}] {x['resume'][:12]} x {x['job'][:16]:<16} {x['requirement_id']:<4} "
              f"gold={x['gold']:<12} judge={x['judge']:<12} {x['judge_reason'][:70]}")
    out = HERE / "out" / "judge_eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"counts": dict(counts), "n": n, "disagreements": rows}, indent=2,
                              ensure_ascii=False), encoding="utf-8")
    print(f"\nDetails: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
