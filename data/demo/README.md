# Offline demo data

`sample_resume_profile.json` is the structured profile of the synthetic sample resume
(`src/resume-extractor/tests/resumes/08_dense_ds.txt`), the same fixture the matcher tests use.

When the API runs in offline demo mode (no Google Cloud project configured, or
`CAREERGRAPH_OFFLINE=1`), it uses this profile instead of calling the LLM resume extractor,
ranks jobs with BM25 only instead of Gemini embeddings, and runs the matcher with `--offline`
(requirements that need the LLM judge are reported as "could not be checked automatically").
No cloud credentials are needed, so `docker compose up` works on any machine and in CI.
