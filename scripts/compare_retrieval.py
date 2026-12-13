"""Compare the old and the new retrieval on the same release and the same parsed resumes.

Old (v1): embedding top 2k per role, BM25 on the whole resume text inside those 2k, RRF, keep k.
New (v2): src/retrieval/retrieve.py -- per role and level, embedding (education, bullets, skills) and
          BM25 on skills over the whole pool, RRF; slots shared by level as in the pool; a repeated
          posting (same company and title) takes one slot.
No matching and no LLM: one embedding call per resume and version. For each resume and role it
writes which jobs both keep, which only the new one keeps (entered) and which it drops.

    python scripts/compare_retrieval.py --project ms3-run-513900 \
        --store gs://ms3-run-513900-careergraph/careergraph-v6 --release run_2026-12-11_6cffad5a \
        --profiles "out/*/profile/resume_profile.json" --out compare_retrieval
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def old_shortlist(R, resume: dict, preferences: dict, jobs: list[dict], jds: dict, index: dict, project: str) -> dict:
    """Retrieval v1 as it ran in the phase-5 baseline (embedding-bm25-rrf-v1-k60)."""
    chosen = [j for j in jobs if j["role_family"] in preferences["role_families"] and j["level"] in preferences["levels"]]
    query = R.resume_text(resume)
    vector, _ = R.embed(query, "RETRIEVAL_QUERY", project)
    out = {}
    for role in preferences["role_families"]:
        pool = [j for j in chosen if j["role_family"] == role]
        if not pool:
            continue
        k = min(20, max(1, math.ceil(len(pool) * .30)))
        ranked = sorted(({"job_id": j["job_id"], "similarity": R.cosine(vector, index[j["job_id"]]["vector"])} for j in pool),
                        key=lambda row: (-row["similarity"], row["job_id"]))
        top = ranked[:2 * k]
        by_id = {j["job_id"]: j for j in pool}
        lexical = R.bm25(query, [R.job_text(by_id[row["job_id"]], jds[row["job_id"]]) for row in top])
        order = sorted(range(len(top)), key=lambda i: (-lexical[i], top[i]["job_id"]))
        lexical_rank = {i: rank for rank, i in enumerate(order, 1)}
        rows = sorted(({**row, "embedding_rank": i + 1, "bm25_rank": lexical_rank[i],
                        "rrf_score": 1 / (60 + i + 1) + 1 / (60 + lexical_rank[i])} for i, row in enumerate(top)),
                      key=lambda row: (-row["rrf_score"], row["job_id"]))
        out[role] = rows[:k]
    return out


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--project", required=True)
    cli.add_argument("--store", required=True)
    cli.add_argument("--release", required=True, help="pin the release, e.g. run_2026-12-11_6cffad5a")
    cli.add_argument("--profiles", required=True, help="glob of resume_profile.json files (already parsed)")
    cli.add_argument("--roles", default="DS,DA,MLE,DE")
    cli.add_argument("--levels", default="new_grad,intern")
    cli.add_argument("--out", type=Path, default=Path("compare_retrieval"))
    a = cli.parse_args()
    os.environ.update({"CAREERGRAPH_DATA_STORE": a.store, "GCP_PROJECT_ID": a.project})
    for path in ("src/api-service", "src/job-pipeline", "src/retrieval", "schemas", "shared"):
        sys.path.insert(0, str(ROOT / path))
    import retrieve as R
    from catalog import load_catalog_release

    catalog = load_catalog_release(a.release)
    jobs = json.loads(catalog.jobs.read_text(encoding="utf-8"))
    jds = {row["job_id"]: row for row in (json.loads(x) for x in catalog.jds.read_text(encoding="utf-8").split("\n") if x.strip())}
    index = R.load_index(catalog.vectors)
    meta = {j["job_id"]: j for j in jobs}
    preferences = {"role_families": a.roles.split(","), "levels": a.levels.split(",")}
    a.out.mkdir(parents=True, exist_ok=True)
    lines = [f"# Retrieval v1 vs v2 on {a.release}", "",
             f"Roles {a.roles}; levels {a.levels}. 'kept' = in both; 'entered' = only v2; 'dropped' = only v1.", ""]
    profiles = sorted(glob.glob(a.profiles))
    if not profiles:
        cli.error(f"no file matches {a.profiles}")
    for path in profiles:
        resume = json.loads(Path(path).read_text(encoding="utf-8"))
        name = resume.get("resume_id") or Path(path).parent.parent.name
        old = old_shortlist(R, resume, preferences, jobs, jds, index, a.project)
        new = R.shortlist(resume, preferences, index_path=catalog.vectors, jobs_path=catalog.jobs, jds_path=catalog.jds)
        (a.out / f"{name}.json").write_text(json.dumps({"v1": old, "v2": new}, indent=1), encoding="utf-8")
        lines += [f"## {name}", "", f"Resume skills used by BM25 ({len(new['query_skills'])}): "
                  + ", ".join(new["query_skills"]), ""]
        for group in new["groups"]:
            role = group["role_family"]
            v1 = {row["job_id"]: row for row in old.get(role, [])}
            v2 = {row["job_id"]: row for row in group["candidates"]}
            kept, entered, dropped = [j for j in v2 if j in v1], [j for j in v2 if j not in v1], [j for j in v1 if j not in v2]
            def by_level(ids):
                return ", ".join(f"{lv} {sum(meta[j]['level'] == lv for j in ids)}" for lv in preferences["levels"])
            repeats = [meta[j] for j in group.get("repeated_postings_skipped", [])]
            lines += [f"### {role}: pool {group['pool_count']} ({', '.join(f'{lv} {n}' for lv, n in group.get('level_pool', {}).items())}), "
                      f"keep {group['candidate_count']} -- kept {len(kept)}, entered {len(entered)}, dropped {len(dropped)}", "",
                      f"v1 picked: {by_level(v1)}. v2 picked: {by_level(v2)} (slots {group.get('level_slots')}). "
                      f"Repeated postings skipped by v2: {len(repeats)}"
                      + (" (" + "; ".join(sorted({j["company"] + " / " + j["title"][:40] for j in repeats})) + ")" if repeats else ""), ""]

            def row(job_id, r, tag):
                j = meta[job_id]
                shared = r.get("shared_skills") or sorted(set(new["query_skills"]) & set(R.job_skill_terms(jds[job_id])))
                skills = ", ".join(shared[:6])
                return (f"| {tag} | {j['company']} | {j['title'][:70]} | {j['level']} | {r['similarity']:.3f} | "
                        f"{r['embedding_rank']} | {r.get('bm25_rank')} | {skills} |")
            if entered or dropped:
                lines += ["| | company | title | level | cosine | emb rank | skill rank (v2) / text rank (v1) | shared skills |",
                          "|---|---|---|---|---|---|---|---|"]
                lines += [row(j, v2[j], "entered") for j in entered]
                lines += [row(j, v1[j], "dropped") for j in dropped]
                lines.append("")
        print(f"{name}: v1 {sum(len(v) for v in old.values())} jobs, v2 {len(new['job_ids'])} jobs, "
              f"same {len(set(new['job_ids']) & {r['job_id'] for v in old.values() for r in v})}", flush=True)
    report = a.out / "compare_retrieval.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
