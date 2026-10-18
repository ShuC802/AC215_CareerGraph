# Candidate retrieval

The fixed 239-job snapshot has precomputed `gemini-embedding-001` document vectors in `data/processed/job_embeddings.jsonl`. `retrieve.py` compares each new resume query vector to the hard-filtered pool by exact cosine. For each selected role family it takes 30% of that pool, capped at 20 jobs; BM25 reranks the top twice that many with reciprocal rank fusion. The selected IDs go to the existing matcher. No alias normalization occurs in this stage; original JD quotes and resume evidence remain available for detailed matching.

When `job.json` or saved JD parses change, run this from the repository root after updating the parse snapshot:

```powershell
uv run --project src/api-service python src/retrieval/retrieve.py prepare
```

Preparation reuses job vectors whose snapshot ID and embedding-text hash still match, and calls Vertex only for changed or new jobs. It writes the new index atomically. A user request refuses missing or stale vectors; it never silently matches against an outdated index. Use `GCP_PROJECT_ID` and Google Application Default Credentials for the embedding API.
