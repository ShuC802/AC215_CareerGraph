"""Phase 5 review: run real resumes through the app's own flow against a published release.

For each resume this calls ``app.process`` -- exactly what an upload does: resume parsing (LLM)
-> retrieval (Vertex embeddings) -> per-requirement matching (rules + LLM) -> recommendation.
Then it writes, under ``--out``:

  * ``<resume>/``      the app's run folder (profile, retrieval, matches/, report.json, result.json)
  * ``review.html``    every matched job in rank order; per job every requirement with its quote,
                       the verdict, the reason and the resume lines cited as evidence
  * ``labels.csv``     one row per (resume, job) for marking which rankings and verdicts are wrong

    python scripts/review_resumes.py --project ms3-run-513900 \
        --store gs://ms3-run-513900-careergraph/careergraph-v6 \
        --roles DS,DA,MLE,DE --levels new_grad,intern --out review --resumes a.pdf b.pdf c.pdf

LLM answers are cached under ``<out>/.cache``: a rerun after an interruption repeats no call.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def setup_env(args) -> None:
    os.environ.update({
        "CAREERGRAPH_DATA_STORE": args.store, "GCP_PROJECT_ID": args.project,
        "OPENAI_BASE_URL": f"https://aiplatform.googleapis.com/v1/projects/{args.project}/locations/global/endpoints/openapi",
        "OPENAI_MODEL": args.model, "RESUME_MODEL": args.model,
        "LLM_CACHE_DIR": str((args.out / ".cache").resolve()),
    })
    os.environ.pop("CAREERGRAPH_OFFLINE", None)
    for path in ("src/api-service", "src/job-pipeline", "src/retrieval", "src/recommender", "schemas", "shared"):
        sys.path.insert(0, str(ROOT / path))


def run_one(app, catalog, resume: Path, out: Path, preferences: dict) -> dict:
    folder = out / resume.stem
    if (folder / "result.json").exists():
        return {"resume": resume.stem, "status": "reused"}
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    name = "resume" + resume.suffix.lower()
    shutil.copy(resume, folder / name)
    (folder / "preferences.json").write_text(json.dumps(preferences), encoding="utf-8")
    started = time.time()
    app.process(folder, name, preferences, catalog)
    state = json.loads((folder / "status.json").read_text(encoding="utf-8")) if (folder / "status.json").exists() else {}
    return {"resume": resume.stem, "status": state.get("status"), "seconds": round(time.time() - started),
            "error": (folder / "error.log").read_text(encoding="utf-8")[-1500:] if (folder / "error.log").exists() else None}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


VERDICT_COLOR = {"supported": "#1a7f37", "met": "#1a7f37", "partial": "#9a6700", "uncertain": "#9a6700",
                 "unknown": "#9a6700", "insufficient": "#cf222e", "not_met": "#cf222e"}


def review(out: Path, catalog, resumes: list[str]) -> None:
    jobs = {j["job_id"]: j for j in load(catalog.jobs)}
    parts, rows = [], []
    e = html.escape
    for name in resumes:
        folder = out / name
        if not (folder / "report.json").exists():
            parts.append(f"<h2>{e(name)}</h2><p>No report: see {e(str(folder))}/error.log</p>")
            continue
        report, result = load(folder / "report.json"), load(folder / "result.json")
        profile = load(folder / "profile" / "resume_profile.json")
        retrieval = load(folder / "retrieval.json")
        lines = {x["id"]: x["source_text"] for k in ("education", "experience", "evidence") for x in profile[k]}
        jds = {}
        for line in (folder / "shortlist.jsonl").read_text(encoding="utf-8").split("\n"):
            if line.strip():
                jd = json.loads(line)
                jds[jd["job_id"]] = jd
        shown = {c["job_id"]: c for c in result["jobs"]}
        matches = {}
        for path in (folder / "matches").glob("*.json"):
            data = load(path)
            if isinstance(data, dict) and "job_id" in data and "results" in data:
                matches[data["job_id"]] = data
        parts.append(f"<h2>{e(name)}</h2><p>{len(profile['evidence'])} resume bullets, "
                     f"{len(profile['skills_listed'])} listed skills. Retrieval pool {retrieval['pool_count']}, "
                     f"matched {len(report['jobs'])}; the app shows {len(shown)} cards (marked ★).</p>")
        for advice in report["jobs"]:
            job, jd = jobs[advice["job_id"]], jds[advice["job_id"]]
            match = matches[advice["job_id"]]
            reqs = {r["id"]: r for r in jd["requirements"]}
            cov = advice["required_coverage"]
            star = "★ " if advice["job_id"] in shown else ""
            head = (f"{star}#{advice['rank']} {e(job['company'])} — {e(job['title'])} "
                    f"<small>({job['level']}, {job['role_family']}) action <b>{advice['action']}</b>, "
                    f"eligibility <b>{advice['eligibility']}</b>, match score <b>{advice.get('match_score')}</b>, required coverage "
                    f"<b>{'—' if cov is None else f'{cov:.0%}'}</b></small>")
            body = ["<table><tr><th>priority</th><th>kind</th><th>requirement (JD quote)</th><th>verdict</th>"
                    "<th>reason</th><th>resume evidence</th></tr>"]
            order = {"eligibility": 0, "required": 1, "preferred": 2}
            for r in sorted(match["results"], key=lambda r: order[r["priority"]]):
                q = reqs[r["requirement_id"]]
                skills = ", ".join(s["raw"] for s in q.get("skills_any_of") or [])
                evidence = "<br>".join(f"<i>{e(i)}</i> {e(lines.get(i, '')[:140])}" for i in r["evidence_ids"])
                body.append(f"<tr><td>{r['priority']}</td><td>{q['kind']}{f'<br><small>{e(skills)}</small>' if skills else ''}</td>"
                            f"<td>{e(q['source_quote'])}</td>"
                            f"<td style='color:{VERDICT_COLOR.get(r['status'], '#000')}'><b>{r['status']}</b>"
                            f"<br><small>{r['method']}, {r['evidence_type']}</small></td>"
                            f"<td><small>{e(r['reason'])}</small></td><td><small>{evidence}</small></td></tr>")
            body.append("</table>")
            notes = "".join(f"<li>{e(n if isinstance(n, str) else json.dumps(n))}</li>" for n in advice.get("notes", []))
            parts.append(f"<details><summary>{head}</summary><p><a href='{e(job['source']['url'])}'>posting</a></p>"
                         f"{f'<ul>{notes}</ul>' if notes else ''}{''.join(body)}</details>")
            counts = {}
            for r in match["results"]:
                counts[r["status"]] = counts.get(r["status"], 0) + 1
            rows.append({"resume": name, "rank": advice["rank"], "shown_in_app": "yes" if star else "",
                         "company": job["company"], "title": job["title"], "level": job["level"],
                         "action": advice["action"], "eligibility": advice["eligibility"],
                         "required_coverage": "" if cov is None else round(cov, 2),
                         "match_score": "" if advice.get("match_score") is None else advice["match_score"],
                         "verdicts": json.dumps(counts), "url": job["source"]["url"],
                         "should_rank (higher/ok/lower/drop)": "", "wrong_verdicts (req ids)": "", "notes": ""})
    style = ("body{font:14px system-ui;margin:24px;max-width:1400px}details{border:1px solid #ddd;border-radius:6px;"
             "margin:6px 0;padding:6px 10px}summary{cursor:pointer}table{border-collapse:collapse;width:100%;margin:8px 0}"
             "td,th{border:1px solid #e5e5e5;padding:4px 6px;vertical-align:top;text-align:left}th{background:#f6f8fa}")
    (out / "review.html").write_text(f"<!doctype html><meta charset=utf-8><title>CareerGraph review</title>"
                                     f"<style>{style}</style><h1>CareerGraph phase 5 review</h1>{''.join(parts)}",
                                     encoding="utf-8")
    with (out / "labels.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["resume"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--project", required=True)
    cli.add_argument("--store", required=True, help="gs://bucket/prefix of the published releases")
    cli.add_argument("--resumes", nargs="+", type=Path, required=True)
    cli.add_argument("--roles", default="DS,DA,MLE,DE")
    cli.add_argument("--levels", default="new_grad,intern")
    cli.add_argument("--model", default="openai/gpt-oss-120b-maas")
    cli.add_argument("--out", type=Path, default=Path("review"))
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    setup_env(args)
    import app  # noqa: E402 - after the environment is set
    from catalog import load_catalog_release  # noqa: E402

    catalog = load_catalog_release()
    preferences = {"role_families": args.roles.split(","), "levels": args.levels.split(",")}
    with ThreadPoolExecutor(len(args.resumes)) as pool:
        for outcome in pool.map(lambda r: run_one(app, catalog, r, args.out, preferences), args.resumes):
            print(json.dumps(outcome)[:2000])
    review(args.out, catalog, [r.stem for r in args.resumes])
    print("Wrote", args.out / "review.html", "and", args.out / "labels.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
