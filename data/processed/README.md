# JD requirements snapshot

`jd_requirements.jsonl` contains 239 jobs from `../jobs/job.json` in source order. The original `job.json` SHA-256 is `7550b134518b02c692f9ef888639645ae4489bbca567964a74278e5144c3ba95`. The run used parser `jd-parser-v0.7.9-heading-coverage` and Vertex model `openai/gpt-oss-120b-maas` on 2026-10-16.

`careergraph.sqlite` is a clean handoff snapshot with `snapshots`, `jobs`, and `jd_parses` tables. It contains the 239 source jobs and only the 239 final `v0.7.9` parse rows; earlier experimental parse versions and run traces remain local.

The 239 outputs passed schema, unique-requirement-ID, and exact-source-quote checks. They contain 3,282 requirements: 1,613 required, 1,277 preferred, and 392 eligibility. The parser marked 583 requirements unresolved. These are structural and descriptive results, **not** a measured semantic accuracy rate or an exhaustive human review.

The local run's review queue flags 98 distinct jobs for inspection. Zero explicit eligibility gates do not automatically mean an extraction error. Downstream matching must treat unresolved qualification paths as unknown, retain each raw quote, and avoid turning an unreviewed parser label into a confirmed eligibility decision.

Alias/canonical skill normalization was not applied during this JD extraction. The matcher may use `../aliases.json` at matching time. A retrieval or reranking component can read these raw requirements and the original descriptions, then pass selected job IDs to the matcher.

`job_embeddings.jsonl` contains 239 Vertex `gemini-embedding-001` document vectors (768 dimensions) produced during the 2026-10-18 local retrieval experiment. Each row records `job_id`, `snapshot_id`, source content hash, embedding-text SHA-256, model, region, dimensions, text version, and vector. The index was copied only after every row was checked against this repository's current `job.json` and `jd_requirements.jsonl`. It uses raw title and requirement quotes, without alias normalization. When jobs or their parsed requirements change, run `python src/retrieval/retrieve.py prepare` with `GCP_PROJECT_ID` and Google Application Default Credentials; unchanged records are reused.
