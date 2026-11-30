"""Write a job-catalog release into a local folder, in the same layout the cloud pipeline publishes.

The API reads a release when CAREERGRAPH_DATA_STORE points at a store (a local folder or gs://...):

    <store>/live/current.json                      {"release_id": ...}
    <store>/releases/<id>/manifest.json            keys, SHA-256 hashes, indexed_job_count
    <store>/releases/<id>/jobs.json                job metadata (role_family, level, ...)
    <store>/releases/<id>/jd_requirements.jsonl    one JDRequirements per job
    <store>/releases/<id>/job_embeddings.jsonl     one vector row per job

Use it to try release mode without cloud access, and in tests. By default it copies the
fixed 239-job development baseline; --roles/--levels/--limit make a smaller release.

    uv run --no-sync --project src/api-service python scripts/make_local_release.py --store runtime/local-store
    $env:CAREERGRAPH_DATA_STORE = "runtime/local-store"   # PowerShell; bash: export CAREERGRAPH_DATA_STORE=...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
JOBS = REPO / "data" / "jobs" / "job.json"
JDS = REPO / "data" / "processed" / "jd_requirements.jsonl"
VECTORS = REPO / "data" / "processed" / "job_embeddings.jsonl"


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def _jsonl(rows: list[dict]) -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows).encode("utf-8")


def make_release(store: Path, release_id: str, *, jobs_path: Path = JOBS, jds_path: Path = JDS,
                 vectors_path: Path = VECTORS, roles: set[str] | None = None, levels: set[str] | None = None,
                 limit: int | None = None, make_live: bool = True,
                 level_basis: dict[str, str] | None = None) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", release_id):
        raise ValueError("Release ID may only use letters, digits, '_' and '-'")
    jobs = json.loads(jobs_path.read_text(encoding="utf-8-sig"))
    jobs = [job for job in jobs if (not roles or job["role_family"] in roles)
            and (not levels or job["level"] in levels)]
    jobs = sorted(jobs, key=lambda job: job["job_id"])[:limit]
    if not jobs:
        raise ValueError("No jobs match the requested roles/levels")
    wanted = {job["job_id"] for job in jobs}
    jds = {row["job_id"]: row for row in _rows(jds_path) if row["job_id"] in wanted}
    vectors = {row["job_id"]: row for row in _rows(vectors_path) if row["job_id"] in wanted}
    missing = sorted(wanted - set(jds)) + sorted(wanted - set(vectors))
    if missing:
        raise ValueError(f"Jobs without a parse or vector: {missing[:5]}")
    for job in jobs:
        if jds[job["job_id"]]["snapshot_id"] != job["snapshot_id"]:
            raise ValueError(f"Snapshot mismatch: {job['job_id']}")

    prefix = f"releases/{release_id}"
    folder = store / prefix
    if folder.exists():
        raise FileExistsError(f"Release already exists: {folder}")
    artifacts = {
        "jobs": (f"{prefix}/jobs.json",
                 (json.dumps(jobs, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")),
        "parses": (f"{prefix}/jd_requirements.jsonl", _jsonl([jds[job["job_id"]] for job in jobs])),
        "vectors": (f"{prefix}/job_embeddings.jsonl", _jsonl([vectors[job["job_id"]] for job in jobs])),
    }
    if level_basis is not None:   # optional job_levels.jsonl, as the cloud pipeline writes it
        artifacts["levels"] = (f"{prefix}/job_levels.jsonl", _jsonl([
            {"job_id": job["job_id"], "level": job["level"], "level_basis": level_basis.get(job["job_id"], "title")}
            for job in jobs]))
    folder.mkdir(parents=True)
    for key, data in artifacts.values():
        (store / key).write_bytes(data)
    manifest = {
        "release_id": release_id,
        "source": "scripts/make_local_release.py",
        "jobs_key": artifacts["jobs"][0], "parses_key": artifacts["parses"][0],
        "vectors_key": artifacts["vectors"][0],
        "artifact_sha256": {name: hashlib.sha256(data).hexdigest() for name, (_, data) in artifacts.items()},
        "indexed_job_count": len(jobs),
    }
    if "levels" in artifacts:
        manifest["levels_key"] = artifacts["levels"][0]
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if make_live:
        (store / "live").mkdir(parents=True, exist_ok=True)
        (store / "live" / "current.json").write_text(json.dumps({"release_id": release_id}) + "\n",
                                                     encoding="utf-8")
    return manifest


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--store", type=Path, required=True, help="Local folder used as CAREERGRAPH_DATA_STORE")
    cli.add_argument("--release-id", default="local_baseline")
    cli.add_argument("--jobs", type=Path, default=JOBS)
    cli.add_argument("--jds", type=Path, default=JDS)
    cli.add_argument("--vectors", type=Path, default=VECTORS)
    cli.add_argument("--roles", nargs="*", help="Keep only these role families, e.g. DS MLE")
    cli.add_argument("--levels", nargs="*", help="Keep only these levels, e.g. intern new_grad")
    cli.add_argument("--limit", type=int)
    cli.add_argument("--no-live", action="store_true", help="Do not point live/current.json at this release")
    args = cli.parse_args()
    manifest = make_release(args.store, args.release_id, jobs_path=args.jobs, jds_path=args.jds,
                            vectors_path=args.vectors, roles=set(args.roles or []),
                            levels=set(args.levels or []), limit=args.limit, make_live=not args.no_live)
    print(f"Wrote release {manifest['release_id']} with {manifest['indexed_job_count']} jobs to {args.store}")


if __name__ == "__main__":
    main()
