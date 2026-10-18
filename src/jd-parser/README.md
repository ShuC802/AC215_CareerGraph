# JD parser

`parse_jobs.py` reads one `Job` or an array of jobs and writes one
`JDRequirements` JSON object per line. The shared contracts are
`../../schemas/models.py`; the snapshot input is `../../data/jobs/job.json`.

`clause_router.py` splits the JD into source lines, uses explicit section and
sentence cues to route applicant conditions into `eligibility`, `required`, or
`preferred`, and ignores responsibilities, marketing, benefits, and recruiting
process text. It retains exact source quotes and does not normalize skills.
Unknown candidate clauses are sent together in one model request. Compound
degree/years OR conditions, including adjacent lines separated by `OR`, go to
a qualification request that extracts the alternative paths with source spans.
The parser copies exact JD wording back from the source when the model changes
only whitespace. It does not normalize skills. A qualification is marked
resolved only when its entire wording fits the simple degree + minimum years
contract; otherwise any partial paths remain audit data and the matcher treats
the whole condition as unresolved. An unrecognized document that produces no local requirements
falls back to model review instead of silently yielding an empty result.

From the project root:

```bash
python shared/job_store.py --input data/jobs/job.json --db out/careergraph.sqlite
python src/jd-parser/parse_jobs.py --input data/jobs/job.json --output out/jd_requirements.jsonl --db out/careergraph.sqlite --model "$OPENAI_MODEL"
docker build -f src/jd-parser/Dockerfile -t careergraph-jd .
```

Set `OPENAI_BASE_URL` and `OPENAI_MODEL` in the repository `.env`; for Google
Cloud MaaS, the client uses Application Default Credentials at runtime. The
batch command validates all inputs before model calls and writes
its JSONL output only after every selected job parses successfully. Existing output
files are not overwritten. Each completed parse is committed to SQLite immediately;
rerunning the same command after a failure reuses results for the same job,
description hash, parser version, and model. A failed job is attempted again on
the next run; there is no automatic retry loop. The SQLite database is a derived
working store, and the source job snapshot file remains unchanged. See
`../../docs/DATA_VERSIONING.md`.

Earlier canonical-skill tests are historical and are not included in this branch.
The current parsed snapshot is `../../data/processed/jd_requirements.jsonl`;
see its README for the validation scope and unresolved conditions.
