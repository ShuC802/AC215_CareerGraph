"""Create only the document embeddings needed by an audited job release."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

from .contract import sha256
from .ingest import read_jsonl
from .storage import ObjectStore

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src" / "retrieval"))
from retrieve import DIMENSIONS, MODEL, REGION, TEXT_VERSION, embed, job_text, project_id  # noqa: E402


def index_run(store: ObjectStore, run_id: str, *, embedder=None, project: str | None = None) -> dict:
    ingest = store.read_json(f"runs/{run_id}/ingest.json")
    jobs = read_jsonl(store.read_bytes(ingest["snapshot_key"]))
    embedder = embedder or embed
    counts = Counter()
    for job in jobs:
        job_id = job["job_id"]
        status_key = f"runs/{run_id}/index_status/{job_id}.json"
        if store.exists(status_key) and store.read_json(status_key)["status"] in {"indexed", "closed", "role_level_unknown"}:
            counts[store.read_json(status_key)["status"]] += 1
            continue
        audit = store.read_json(f"runs/{run_id}/audit_status/{job_id}.json")
        if job["source_status"] != "OPEN":
            payload = {"job_id": job_id, "status": "closed"}
        elif audit["status"] != "parsed_ready":
            payload = {"job_id": job_id, "status": audit["status"]}
        elif job["role_family"] is None or job["level"] is None:
            payload = {"job_id": job_id, "status": "role_level_unknown"}
        else:
            try:
                jd = store.read_json(audit["result_key"])
                value = job_text(job, jd)
                digest = sha256(value)
                vector_key = sha256("|".join((digest, MODEL, str(DIMENSIONS), TEXT_VERSION)))
                cache_key = f"derived/vectors/{job_id}/{vector_key[:32]}.json"
                if store.exists(cache_key):
                    row = store.read_json(cache_key)
                    reused = True
                else:
                    vector, _ = embedder(value, "RETRIEVAL_DOCUMENT", project or project_id(), job["title"])
                    if len(vector) != DIMENSIONS:
                        raise ValueError(f"Embedding dimension mismatch for {job_id}")
                    row = {"job_id": job_id, "text_sha256": digest, "model": MODEL,
                           "region": REGION, "dimensions": DIMENSIONS,
                           "text_version": TEXT_VERSION, "vector": vector}
                    store.write_json(cache_key, row)
                    reused = False
                if row["text_sha256"] != digest or len(row["vector"]) != DIMENSIONS:
                    raise ValueError("Cached vector is stale or incomplete")
                payload = {"job_id": job_id, "status": "indexed", "vector_key": cache_key,
                           "text_sha256": digest, "reused": reused}
            except Exception as exc:
                payload = {"job_id": job_id, "status": "embed_failed", "error_type": type(exc).__name__,
                           "error": str(exc)[:500]}
        store.write_json(status_key, payload, create_only=not store.exists(status_key))
        counts[payload["status"]] += 1
    summary = {"run_id": run_id, "counts": dict(counts), "job_count": len(jobs)}
    store.write_json(f"runs/{run_id}/index_summary.json", summary, create_only=False)
    return summary
