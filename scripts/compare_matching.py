"""Compare two review_resumes.py runs: what each job's recommended action was before and after.

    python scripts/compare_matching.py --before review/out --after review/out_v2 --out compare_matching.md

Reads only the run folders (labels.csv, matches/, shortlist.jsonl): no cloud calls.
For each resume:
  * action changes for the jobs matched in both runs (a count table, then every changed job with the
    requirement verdicts that changed and their JD quotes)
  * jobs only in one run (the shortlist changed with retrieval v3)
  * the 8 cards the app shows, before and after
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

ACTIONS = ["apply", "reframe", "build", "needs_review"]


def labels(run: Path) -> dict[str, list[dict]]:
    """labels.csv rows per resume, each with its job_id (report.json lists the jobs in rank order)."""
    by_resume: dict[str, list[dict]] = {}
    with (run / "labels.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            by_resume.setdefault(row["resume"], []).append(row)
    for name, rows in by_resume.items():
        ranked = json.loads((run / name / "report.json").read_text(encoding="utf-8"))["jobs"]
        for row in rows:
            row["job_id"] = ranked[int(row["rank"]) - 1]["job_id"]
    return by_resume


def verdicts(folder: Path) -> dict[str, dict[str, dict]]:
    """job_id -> requirement_id -> {status, priority, quote, reason}"""
    quotes = {}
    for line in (folder / "shortlist.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            jd = json.loads(line)
            quotes[jd["job_id"]] = {q["id"]: q["source_quote"] for q in jd["requirements"]}
    out = {}
    for path in (folder / "matches").glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "results" in data:
            q = quotes.get(data["job_id"], {})
            out[data["job_id"]] = {r["requirement_id"]: {"status": r["status"], "priority": r["priority"],
                                                         "quote": q.get(r["requirement_id"], ""),
                                                         "reason": r.get("reason", "")}
                                   for r in data["results"]}
    return out


def short(text: str, n: int = 110) -> str:
    text = " ".join(text.split()).replace("|", "/")
    return text if len(text) <= n else text[: n - 1] + "…"


def compare(before: Path, after: Path) -> str:
    lb, la = labels(before), labels(after)
    md = [f"# Matching before vs after\n\nbefore: `{before}`  \nafter: `{after}`\n"]
    for name in sorted(set(lb) | set(la)):
        rb = {r["job_id"]: r for r in lb.get(name, [])}
        ra = {r["job_id"]: r for r in la.get(name, [])}
        both = [u for u in ra if u in rb]
        vb, va = verdicts(before / name), verdicts(after / name)
        md.append(f"\n## {name}\n\nmatched: before {len(rb)}, after {len(ra)}, in both {len(both)}\n")

        md.append("\n**Action counts (all matched jobs)**\n\n| action | before | after |\n|---|---|---|")
        cb, ca = Counter(r["action"] for r in rb.values()), Counter(r["action"] for r in ra.values())
        md += [f"| {a} | {cb[a]} | {ca[a]} |" for a in ACTIONS]

        moves = Counter((rb[u]["action"], ra[u]["action"]) for u in both)
        md.append("\n**Jobs in both runs: before (rows) → after (columns)**\n\n| | " + " | ".join(ACTIONS) + " |\n|"
                  + "---|" * (len(ACTIONS) + 1))
        md += [f"| {a} | " + " | ".join(str(moves[(a, b)] or "") for b in ACTIONS) + " |" for a in ACTIONS]

        changed = [u for u in both if rb[u]["action"] != ra[u]["action"]
                   or rb[u]["eligibility"] != ra[u]["eligibility"]]
        md.append(f"\n**{len(changed)} jobs changed action or eligibility**\n")
        for u in sorted(changed, key=lambda u: int(ra[u]["rank"])):
            b, a = rb[u], ra[u]
            md.append(f"- **{b['company']} — {b['title']}** ({a['level']}): {b['action']} → **{a['action']}**, "
                      f"eligibility {b['eligibility']} → {a['eligibility']}, coverage "
                      f"{b['required_coverage'] or '—'} → {a['required_coverage'] or '—'}, match score "
                      f"{b.get('match_score') or '—'} → {a.get('match_score') or '—'}")
            job = a["job_id"]                                   # same release: same job_id in both runs
            if job in va and job in vb:
                for rid, x in va[job].items():
                    y = vb[job].get(rid)
                    if y and y["status"] != x["status"]:
                        md.append(f"  - {rid} ({x['priority']}) {y['status']} → **{x['status']}**: "
                                  f"\"{short(x['quote'])}\" — {short(x['reason'], 160)}")

        for label, mine, other in (("Only before (dropped by retrieval)", rb, ra), ("Only after (new)", ra, rb)):
            only = [r for u, r in mine.items() if u not in other]
            md.append(f"\n**{label}: {len(only)}**\n")
            md += [f"- {r['company']} — {r['title']} ({r['level']}): {r['action']}" for r in
                   sorted(only, key=lambda r: int(r["rank"]))]

        md.append("\n**The 8 cards the app shows**\n\n| # | before | after |\n|---|---|---|")
        sb = [r for r in sorted(rb.values(), key=lambda r: int(r["rank"])) if r["shown_in_app"]]
        sa = [r for r in sorted(ra.values(), key=lambda r: int(r["rank"])) if r["shown_in_app"]]
        for i in range(max(len(sb), len(sa))):
            cell = [f"{r['company']} — {short(r['title'], 50)} ({r['action']}"
                    f"{', ' + r['match_score'] if r.get('match_score') else ''})" if r else "" for r in
                    (sb[i] if i < len(sb) else None, sa[i] if i < len(sa) else None)]
            md.append(f"| {i + 1} | {cell[0]} | {cell[1]} |")
    return "\n".join(md) + "\n"


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument("--before", type=Path, required=True)
    cli.add_argument("--after", type=Path, required=True)
    cli.add_argument("--out", type=Path, default=Path("compare_matching.md"))
    args = cli.parse_args()
    args.out.write_text(compare(args.before, args.after), encoding="utf-8")
    print(args.out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
