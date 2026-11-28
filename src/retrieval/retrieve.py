"""Versioned job vectors and per-request embedding + lexical retrieval.

Job embeddings are prepared offline. A request embeds only the new resume, then
reranks the hard-filtered jobs. Raw JD quotes and resume evidence are preserved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "shared"))
import llm_client  # noqa: E402,F401  loads repo .env

MODEL = "gemini-embedding-001"
REGION = "us-central1"
DIMENSIONS = 768
TEXT_VERSION = "raw-requirement-text-v1"
RERANK_VERSION = "embedding-bm25-rrf-v1-k60"
INDEX = REPO / "data" / "processed" / "job_embeddings.jsonl"
JOBS = REPO / "data" / "jobs" / "job.json"
JDS = REPO / "data" / "processed" / "jd_requirements.jsonl"


def project_id() -> str:
    explicit = os.environ.get("GCP_PROJECT_ID", "")
    if explicit:
        return explicit
    match = re.search(r"/projects/([^/]+)/", os.environ.get("OPENAI_BASE_URL", ""))
    if match:
        return match.group(1)
    raise ValueError("Set GCP_PROJECT_ID for Vertex embeddings")


def load_catalog(jobs_path: Path | None = None, jds_path: Path | None = None) -> tuple[list[dict], dict[str, dict]]:
    jobs_path = jobs_path or JOBS
    jds_path = jds_path or JDS
    jobs = json.loads(jobs_path.read_text(encoding="utf-8-sig"))
    jds = {j["job_id"]: j for line in jds_path.read_text(encoding="utf-8-sig").splitlines()
           if line.strip() for j in [json.loads(line)]}
    if len(jobs) != len(jds) or len({j["job_id"] for j in jobs}) != len(jobs):
        raise ValueError("Job and parsed-JD snapshots have different or duplicate IDs")
    for job in jobs:
        if jds[job["job_id"]]["snapshot_id"] != job["snapshot_id"]:
            raise ValueError(f"Snapshot mismatch: {job['job_id']}")
    return jobs, jds


def job_text(job: dict, jd: dict) -> str:
    quotes, seen = [], set()
    for priority in ("required", "eligibility", "preferred"):
        for req in jd["requirements"]:
            quote = req["source_quote"].strip()
            if req["priority"] == priority and quote and quote not in seen:
                seen.add(quote)
                quotes.append(f"{priority}: {quote}")
    return "\n".join([f"Job title: {job['title']}"] + quotes)[:6000]


def resume_text(resume: dict) -> str:
    return "\n".join(x["source_text"] for section in ("education", "experience", "projects", "evidence")
                     for x in resume.get(section, []) if x.get("source_text"))[:6000]


def text_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def embed(value: str, task: str, project: str, title: str | None = None) -> tuple[list[float], dict]:
    import google.auth
    import google.auth.transport.requests
    import requests

    credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    credentials.refresh(google.auth.transport.requests.Request())
    url = (f"https://{REGION}-aiplatform.googleapis.com/v1/projects/{project}/locations/{REGION}"
           f"/publishers/google/models/{MODEL}:predict")
    instance = {"content": value, "task_type": task}
    if title:
        instance["title"] = title
    body = {"instances": [instance], "parameters": {"outputDimensionality": DIMENSIONS}}
    started = time.monotonic()
    for attempt in range(5):
        response = requests.post(url, headers={"Authorization": f"Bearer {credentials.token}",
                                               "Content-Type": "application/json",
                                               "x-goog-user-project": project}, json=body, timeout=120)
        if response.status_code in (429, 500, 502, 503, 504) and attempt < 4:
            time.sleep(min(30, 2 ** (attempt + 1)))
            continue
        response.raise_for_status()
        payload = response.json()["predictions"][0]["embeddings"]
        stats = payload.get("statistics", {})
        if stats.get("truncated"):
            raise ValueError("Embedding input was truncated")
        vector = payload["values"]
        if len(vector) != DIMENSIONS:
            raise ValueError(f"Expected {DIMENSIONS} dimensions, got {len(vector)}")
        return vector, {"seconds": round(time.monotonic() - started, 3),
                        "token_count": stats.get("token_count"), "retries": attempt}
    raise AssertionError("Unreachable")


def load_index(path: Path = INDEX) -> dict[str, dict]:
    if not path.exists():
        raise FileNotFoundError(f"No job vectors at {path}; run retrieve.py prepare first")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    index = {row["job_id"]: row for row in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate job vector IDs")
    return index


def prepare_index(path: Path = INDEX, *, jobs_path: Path | None = None, jds_path: Path | None = None) -> dict:
    """Reuse unchanged vectors; embed only new/changed JD text after a job update."""
    project = project_id()
    jobs, jds = load_catalog(jobs_path, jds_path) if jobs_path or jds_path else load_catalog()
    old = load_index(path) if path.exists() else {}
    rows, created = [], 0
    for job in jobs:
        jd = jds[job["job_id"]]
        value = job_text(job, jd)
        digest = text_hash(value)
        cached = old.get(job["job_id"])
        if cached and cached.get("text_sha256") == digest \
                and cached.get("model") == MODEL and cached.get("dimensions") == DIMENSIONS \
                and cached.get("text_version") == TEXT_VERSION:
            rows.append({**cached, "snapshot_id": job["snapshot_id"],
                         "content_hash": job.get("content_hash")})
            continue
        vector, _ = embed(value, "RETRIEVAL_DOCUMENT", project, job["title"])
        rows.append({"job_id": job["job_id"], "snapshot_id": job["snapshot_id"],
                     "content_hash": job.get("content_hash"), "text_sha256": digest,
                     "model": MODEL, "region": REGION, "dimensions": DIMENSIONS,
                     "text_version": TEXT_VERSION, "vector": vector})
        created += 1
        print(f"Embedded {created} changed job(s): {job['job_id']}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".jsonl.tmp")
    temp.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    temp.replace(path)
    return {"jobs": len(rows), "embedded": created, "reused": len(rows) - created}


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    aa = math.sqrt(sum(x * x for x in a))
    bb = math.sqrt(sum(y * y for y in b))
    return dot / (aa * bb) if aa and bb else 0.0


def terms(value: str) -> list[str]:
    return re.findall(r"[a-z0-9][a-z0-9+#.-]*", value.casefold())


def bm25(query: str, documents: list[str]) -> list[float]:
    tokens = [terms(value) for value in documents]
    words = set(terms(query))
    lengths = [len(value) for value in tokens]
    average = sum(lengths) / len(lengths) if lengths else 1
    df = Counter(word for value in tokens for word in set(value) & words)
    count = len(documents)
    scores = []
    for value in tokens:
        frequencies = Counter(value)
        score = 0.0
        for word in words:
            frequency = frequencies[word]
            if frequency:
                idf = math.log(1 + (count - df[word] + .5) / (df[word] + .5))
                score += idf * (frequency * 2.2) / (frequency + 1.2 * (.25 + .75 * len(value) / average))
        scores.append(score)
    return scores


def shortlist(resume: dict, preferences: dict, *, index_path: Path = INDEX,
              jobs_path: Path | None = None, jds_path: Path | None = None,
              database_url: str | None = None, offline: bool = False) -> dict:
    """Return candidate IDs and trace. Each selected role gets its own 30%/20 cap.

    offline=True ranks each role's pool with BM25 alone (no embedding call), for the
    credential-free demo mode and tests; the per-role caps are the same."""
    if offline:
        return _shortlist_offline(resume, preferences, jobs_path=jobs_path, jds_path=jds_path)
    project = project_id()
    jobs, jds = load_catalog(jobs_path, jds_path) if jobs_path or jds_path else load_catalog()
    index = load_index(index_path)
    chosen = [job for job in jobs if job["role_family"] in preferences["role_families"]
              and job["level"] in preferences["levels"]]
    if not chosen:
        return {"job_ids": [], "pool_count": 0, "groups": [], "embedding": None}
    for job in chosen:
        row = index.get(job["job_id"])
        expected = text_hash(job_text(job, jds[job["job_id"]]))
        if not row or row.get("snapshot_id") != job["snapshot_id"] or row.get("text_sha256") != expected \
                or row.get("model") != MODEL or row.get("dimensions") != DIMENSIONS \
                or row.get("text_version") != TEXT_VERSION or len(row.get("vector", [])) != DIMENSIONS:
            raise ValueError(f"Missing or stale job vector for {job['job_id']}; run retrieve.py prepare")
    query = resume_text(resume)
    if not query.strip():
        raise ValueError("Resume profile has no evidence text to embed")
    vector, stats = embed(query, "RETRIEVAL_QUERY", project)
    groups, selected = [], []
    for role in preferences["role_families"]:
        pool = [job for job in chosen if job["role_family"] == role]
        if not pool:
            continue
        k = min(20, max(1, math.ceil(len(pool) * .30)))
        ranked = sorted(({"job_id": job["job_id"], "similarity": cosine(vector, index[job["job_id"]]["vector"])}
                         for job in pool), key=lambda row: (-row["similarity"], row["job_id"]))
        top = ranked[:min(len(ranked), 2 * k)]
        lexical = bm25(query, [job_text(next(j for j in pool if j["job_id"] == row["job_id"]),
                                            jds[row["job_id"]]) for row in top])
        lexical_order = sorted(range(len(top)), key=lambda i: (-lexical[i], top[i]["job_id"]))
        lexical_rank = {i: rank for rank, i in enumerate(lexical_order, 1)}
        reranked = sorted(({**row, "embedding_rank": i + 1, "bm25_rank": lexical_rank[i],
                            "rrf_score": 1 / (60 + i + 1) + 1 / (60 + lexical_rank[i])}
                           for i, row in enumerate(top)), key=lambda row: (-row["rrf_score"], row["job_id"]))
        winners = reranked[:k]
        selected.extend(row["job_id"] for row in winners)
        groups.append({"role_family": role, "pool_count": len(pool), "rerank_count": len(top),
                       "candidate_count": k, "candidates": winners})
    result = {"job_ids": selected, "pool_count": len(chosen), "groups": groups,
              "embedding": {"model": MODEL, "region": REGION, "dimensions": DIMENSIONS,
                            "text_version": TEXT_VERSION, "query_sha256": text_hash(query), **stats}}
    database_url = database_url or os.environ.get("RETRIEVAL_DATABASE_URL")
    if database_url:
        import chunk_store

        # Add original-JD context after ranking; reuse this request's one query embedding.
        result["context"] = chunk_store.retrieve(database_url, jobs, selected, vector)
    return result


def _shortlist_offline(resume: dict, preferences: dict, *, jobs_path: Path | None = None,
                       jds_path: Path | None = None) -> dict:
    jobs, jds = load_catalog(jobs_path, jds_path) if jobs_path or jds_path else load_catalog()
    chosen = [job for job in jobs if job["role_family"] in preferences["role_families"]
              and job["level"] in preferences["levels"]]
    if not chosen:
        return {"job_ids": [], "pool_count": 0, "groups": [], "embedding": None, "mode": "offline-bm25"}
    query = resume_text(resume)
    if not query.strip():
        raise ValueError("Resume profile has no evidence text to rank jobs with")
    groups, selected = [], []
    for role in preferences["role_families"]:
        pool = [job for job in chosen if job["role_family"] == role]
        if not pool:
            continue
        k = min(20, max(1, math.ceil(len(pool) * .30)))
        scores = bm25(query, [job_text(job, jds[job["job_id"]]) for job in pool])
        ranked = sorted(({"job_id": job["job_id"], "bm25_score": round(score, 6)}
                         for job, score in zip(pool, scores)),
                        key=lambda row: (-row["bm25_score"], row["job_id"]))
        winners = [{**row, "bm25_rank": rank} for rank, row in enumerate(ranked[:k], 1)]
        selected.extend(row["job_id"] for row in winners)
        groups.append({"role_family": role, "pool_count": len(pool), "rerank_count": len(pool),
                       "candidate_count": k, "candidates": winners})
    return {"job_ids": selected, "pool_count": len(chosen), "groups": groups,
            "embedding": None, "mode": "offline-bm25"}


def prepare_rag() -> dict:
    """Prepare the separate chunk index without rewriting existing job vectors."""
    import chunk_store

    database_url = os.environ.get("RETRIEVAL_DATABASE_URL")
    if not database_url:
        raise ValueError("Set RETRIEVAL_DATABASE_URL to prepare the pgvector chunk index")
    jobs, _ = load_catalog()
    return chunk_store.prepare(database_url, jobs, lambda text, title:
                               embed(text, "RETRIEVAL_DOCUMENT", project_id(), title)[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "prepare-rag"])
    args = parser.parse_args()
    print(json.dumps(prepare_rag() if args.command == "prepare-rag" else prepare_index(), indent=2))
