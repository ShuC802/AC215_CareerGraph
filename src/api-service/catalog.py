"""Pin one immutable job release for the whole user request."""

from __future__ import annotations

import json
import hashlib
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "job-pipeline"))
from careergraph_jobs.storage import ObjectStore  # noqa: E402


@dataclass(frozen=True)
class Catalog:
    release_id: str
    jobs: Path
    jds: Path
    vectors: Path
    levels: Path | None = None   # optional job_levels.jsonl: where each job's level came from


def _materialize(store: ObjectStore, key: str, destination: Path, expected_hash: str) -> None:
    if destination.exists():
        if hashlib.sha256(destination.read_bytes()).hexdigest() == expected_hash:
            return
        destination.unlink()
    destination.parent.mkdir(parents=True, exist_ok=True)
    data = store.read_bytes(key)
    if hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"Release artifact checksum mismatch: {key}")
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        stream.write(data)
        temporary = Path(stream.name)
    os.replace(temporary, destination)


def load_catalog_release(release_id: str | None = None) -> Catalog:
    root = os.getenv("CAREERGRAPH_DATA_STORE")
    if not root:
        return Catalog("legacy_baseline", REPO / "data" / "jobs" / "job.json",
                       REPO / "data" / "processed" / "jd_requirements.jsonl",
                       REPO / "data" / "processed" / "job_embeddings.jsonl")
    store = ObjectStore(root)
    release_id = release_id or os.getenv("CAREERGRAPH_RELEASE_ID") or store.read_json("live/current.json")["release_id"]
    if not release_id.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Invalid release ID")
    manifest = store.read_json(f"releases/{release_id}/manifest.json")
    if manifest["release_id"] != release_id:
        raise ValueError("Release manifest identity mismatch")
    folder = REPO / "runtime" / "catalogs" / release_id
    files = {
        "jobs": (manifest["jobs_key"], folder / "job.json"),
        "jds": (manifest["parses_key"], folder / "jd_requirements.jsonl"),
        "vectors": (manifest["vectors_key"], folder / "job_embeddings.jsonl"),
    }
    if manifest.get("levels_key"):
        files["levels"] = (manifest["levels_key"], folder / "job_levels.jsonl")
    hashes = manifest["artifact_sha256"]
    for name, (key, path) in files.items():
        if not key.startswith(f"releases/{release_id}/"):
            raise ValueError("Release references an object outside its version")
        _materialize(store, key, path, hashes["parses" if name == "jds" else name])
    catalog = Catalog(release_id, files["jobs"][1], files["jds"][1], files["vectors"][1],
                      files["levels"][1] if "levels" in files else None)
    jobs = json.loads(catalog.jobs.read_text(encoding="utf-8"))
    if len(jobs) != manifest["indexed_job_count"]:
        raise ValueError("Release catalog count mismatch")
    return catalog
