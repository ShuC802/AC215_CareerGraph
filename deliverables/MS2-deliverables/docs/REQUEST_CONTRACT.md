# Matching request contract

The frontend submits these choices to the local FastAPI gateway. A completed local run with the exact same resume bytes and preferences can be replayed for the demo; `fresh=true` in the form forces a new run.

## HTTP input when the API is connected

Use one `multipart/form-data` request with exactly one `resume_file` and repeated selection fields:

```text
resume_file: one PDF or DOCX file, nonempty, at most 10 MiB
role_families: DA
role_families: DS
levels: intern
levels: new_grad
```

At least one role and one level are required. Allowed role values are `DA` (Data Analyst), `DS` (Data Scientist), `MLE` (Machine Learning Engineer), and `DE` (Data Engineer). Allowed level values are `intern` (Internship), `campus` (Campus hire), and `new_grad` (New grad, 0–2 years). Duplicates are invalid. The frontend state uses `roles`; the API maps that to `role_families`. Each selection is OR within its field; a job must satisfy one selected role **and** one selected level.

The API validates file type and size, then calls the resume reader/extractor. The extractor reads PDF, DOCX, or TXT; scanned PDF pages use OCR. For the demo's sample-resume button only, the request sends `sample_resume=true` instead of an uploaded file and the API uses the checked-in synthetic TXT fixture. Exactly one of `resume_file` and `sample_resume` is allowed.

## Backend handoffs

With the optional `compose.rag.yaml` setup, the existing candidate IDs/order are
unchanged. pgvector uses the same resume query vector to retrieve up to two
original-JD chunks for each candidate. A separate `context.json` accompanies
the complete parsed JDs into the matcher; source offsets, hashes, and job IDs
are validated before the judge sees that context. Retrieved employer text never
counts as resume evidence. Saved runs are reused only within the same retrieval
mode, so an earlier job-only result cannot bypass the new context stage.

```text
request resume_file ──> ResumeProfile (education, experience, evidence, raw skills)
request role_families + levels ──> Preferences object ──> job.json hard filter
filtered job IDs + parsed JDs + ResumeProfile ──> matching
```

The current online flow embeds the new ResumeProfile, retrieves and reranks candidates from precomputed job vectors, then sends those candidate IDs to the existing matcher and recommender. `POST /runs` returns a run ID, with `reused=true` when an exact completed local run is available and the job catalog has not changed. `GET /runs/{id}` returns queued/running/complete/failed and the current stage. After retrieval, `GET /runs/{id}/result` returns up to eight **preliminary candidates**, with no eligibility, coverage, or Apply/Build/Reframe claim. As individual jobs finish, it returns a provisional ranking based only on completed matches, including `total_matched` and `candidate_count`. On completion it returns the full recommendation ranking. The complete report and per-job matches remain in the ignored local run directory. JD parsing and job embeddings are prepared offline when the job snapshot changes.

If a parsed JD has no assessable required requirements, its report coverage is `null`, its report action is `needs_review`, and it is excluded from cross-job "within reach" gaps. The API also applies this display guard to older saved reports. Explicit nationality restrictions in the title trigger a review warning. Recognized non-US location names trigger a location and work-authorization warning; they do not filter or demote jobs. These checks do not establish a user's legal eligibility. The application does not infer desired job location from the resume.

`ResumeProfile` never contains preferences. The same parsed resume can be matched again with different selections. `Preferences` is validated by `schemas/models.py` and passed as an independent JSON object in the current CLI (`schemas/examples/preferences.json`). The CLI takes `--resume`, `--preferences`, `--jobs`, and `--jd` separately; it checks job IDs and snapshot IDs before applying the hard filter. The frontend preserves the existing upload and preference screens and adds progressive results.

Extraction stores each skill as `{"raw": "sklearn"}`. The resume's `source_text` and JD's `source_quote` remain available. Alias lookup currently happens in matching and recommendation, using the conservative v0.5 candidate in `data/aliases.json`; its short forms still need review. The two original teammate tables are in `data/alias-candidates/`.
