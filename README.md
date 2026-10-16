# CareerGraph integrated baseline

This branch combines the team's resume extractor, matcher, and recommender with the JD parser and a fixed 239-job snapshot. The matcher and recommender implementations are carried over without behavioral changes in this integration. The frontend and HTTP API are not connected here.

## Data flow

```text
one PDF/DOCX/TXT resume -> src/resume-extractor -> ResumeProfile
role families + levels ------------------------------> hard filter
data/jobs/job.json -> offline JD parsing -> data/processed/jd_requirements.jsonl
ResumeProfile + selected parsed JDs -> src/matcher -> src/recommender
```

`schemas/models.py` defines the shared contracts. Preferences are a separate request input. Resume and JD extraction retain raw text and evidence; `data/aliases.json` is consulted only during matching. The two original alias candidates are retained in `data/alias-candidates/`.

## Data handoff

- `data/jobs/job.json`: 239 original job records, snapshot `snap_2026-10-14`.
- `data/processed/jd_requirements.jsonl`: one parsed `JDRequirements` object per job, in the same source order. Parser version: `jd-parser-v0.7.9-heading-coverage`; model: `openai/gpt-oss-120b-maas` on Vertex AI.
- `data/processed/careergraph.sqlite`: a portable SQLite snapshot containing the same 239 jobs and only the 239 final `v0.7.9` parses. No intermediate parser versions or trace tables are included.
- `data/processed/README.md`: provenance, validation scope, and downstream cautions.

Join the files on `job_id` and require equal `snapshot_id`. Keep raw `description_text` and each `source_quote` available for retrieval and review. A future candidate-retrieval stage can run after preference filtering and before detailed matching; it should return job IDs rather than replacing requirement-level judgments.

The final parse produced 239 structurally valid outputs and 3,282 requirement records. Structural checks cover schema, unique IDs, and verbatim JD quotes. They do not establish semantic accuracy. The local experiment archive contains the detailed routing traces and review queue; those are not part of this branch.

## Code layout

- `src/jd-parser/`: offline JD extraction, clause routing, and evaluation runner.
- `src/resume-extractor/`: file reading, PDF OCR fallback, and raw resume extraction.
- `src/matcher/`: existing rules, matching-time aliases, and capability judge.
- `src/recommender/`: existing deterministic recommendation report.
- `shared/`: model client and SQLite snapshot/parse store.
- `schemas/`: common Pydantic contracts and examples.

Each component has its own `pyproject.toml`. Copy `.env.example` to an untracked `.env` and use Google Application Default Credentials for Vertex calls. The current `run_pipeline.py` is a legacy CLI that parses a JD again; for the fixed 239-job snapshot, pass `data/processed/jd_requirements.jsonl` directly to `src/matcher/match.py` after extracting a resume. No full-snapshot matching run is claimed here.
