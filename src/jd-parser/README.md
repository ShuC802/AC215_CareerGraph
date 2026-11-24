# JD parser

## MS4 local classifier-first logic

`parse_classified.py` is a separate, opt-in local entry point. It consumes an
original job and that job's saved classifier `/predict` response. It does not
submit Vertex jobs, change Cloud Run, refresh the daily queue, update SQLite or
pgvector, or publish a release. The original `parse_jobs.py` path and existing
MS2 contracts remain available to their current consumers.

The local flow is:

1. Verify that every nonempty original line has exactly one matching prediction
   with a finite score in `[0, 1]`. Stale text, duplicate/missing line numbers
   and invalid scores fail before extraction.
2. Admit body lines with `score >= 0.01`, independently of the endpoint's old
   `keep`. Keep heading context even when its own score is low. There is no
   section-average deletion rule and no second legacy section veto.
3. Only for discarded body lines, try narrow Python rescue: alias-backed named
   technology lists, concrete degree-plus-years clauses, and explicit applicant
   conditions (authorization, citizenship, GPA, enrollment, graduation dates,
   onsite days, location, start date and employment duration). Generic soft
   skills, duties, benefits and vague policy wording do not trigger rescue.
   A benefit word veto makes mixed benefit/eligibility prose conservative:
   rescue is not guaranteed for every phrasing.
4. Preserve neighboring degree alternatives and their `OR` connectors as one
   exact source span. A standalone `OR` never becomes a requirement.
5. Structure admitted candidates. Exact known skill expressions and plain
   degree/year alternatives use Python. Other candidates go to the existing
   LLM client for extraction; the old router cannot silently reject them based
   on `responsibility`/`discard` headings. The LLM may return no parts when an
   admitted line contains only irrelevant text, rather than inventing a field.

The new output has three arrays:

| Array | Meaning |
| --- | --- |
| `candidate_requirements` | Explicit skills, education, experience and concrete applicant capabilities. Priority is `required`, `preferred` or `unspecified`. |
| `job_conditions` | Authorization, location/onsite, dates, duration, enrollment, GPA and other applicant conditions. Raw condition values are retained; unnormalized prose stays `needs_review`. |
| `technical_context` | Team tools/stack information. Its priority is always `unspecified`; it cannot directly become a mandatory candidate gap. |

All records retain source quotes, original line numbers, heading and parser
method. Skill groups are AND across groups and OR within each group. Degree
paths are OR, with degree AND years inside each path. Complex/partial paths
stay `needs_review`. Exact quotations, skill names and qualification values are
checked against source text; unknown/missing/repeated LLM candidate IDs fail.
An empty extraction is recorded in `reviewed_without_extraction`.
Invalid LLM JSON/schema/evidence receives up to two format-repair requests.
Each batch is appended only after the complete response validates, and a third
invalid response fails without writing an output file. Network retries remain
the shared client's existing behavior.

The selection trace retains every original exported line, score, decision and
reason, plus source/alias hashes and version metadata. It is separate from the
three extraction arrays. No model weights, training labels, W&B runs or model
service settings are changed. The JSON is an MS4 review contract, not yet wired
to the MS2 matcher/API or the daily pipeline.

Example with a saved classifier response for the exact chosen job:

```sh
python src/jd-parser/parse_classified.py \
  --input data/jobs/job.json --job-id 'src:1787486aa4792c7cab27' \
  --predictions out/stripe-predict.json --output out/stripe-ms4.json \
  --model openai/gpt-oss-120b-maas
```

For selection/rescue only, add `--selection-only`; no LLM credentials are then
needed. Full extraction uses the shared `.env`/ADC setup below. Output paths
must be new; earlier review files are never overwritten.

### Fixed offline benchmark

`tests/fixtures/model3_test_scores.json` stores previously observed deployed
Model 3 scores and native `keep` decisions for the original 36 human-reviewed
test jobs. It contains no new model weights or relabeling; each job's original
text hash is checked before evaluation. This is a development regression
benchmark whose cases have already informed the rules, not unseen-data evidence.

```sh
python src/jd-parser/evaluate_selection.py
python -X utf8 -m pytest -q src/jd-parser/tests
```

| Candidate-admission policy | True requirements / 331 | Noise admitted | Missed |
| --- | ---: | ---: | ---: |
| Historical parser | 279 | 233 | 52 |
| Model 3 native `keep` | 305 | 19 | 26 |
| Score >= 0.01 | 323 | 76 | 8 |
| Score >= 0.01 plus narrow rescue | 325 | 76 | 6 |

These are source-line admission counts. They do not measure the correctness of
the new structured fields or downstream resume matching. Headings and `OR`
connectors are retained as structure and excluded as applicant requirements.

## Existing MS2 parser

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
`../../deliverables/MS2-deliverables/docs/DATA_VERSIONING.md`.

Earlier canonical-skill tests are historical and are not included in this branch.
The current parsed snapshot is `../../data/processed/jd_requirements.jsonl`;
see its README for the validation scope and unresolved conditions.

Version `jd-parser-v0.7.10-compensation-boundary` recognizes the standalone
"Internship experience and compensation" heading as employer information.
Explicit applicant eligibility conditions in that section still survive, and a
later qualifications heading resumes requirement extraction. The version bump
prevents automatic reuse of older cached parses. The October 18 processed
snapshot refresh re-parsed the three affected jobs, explicitly retained earlier
classifications for an identical model-bound paragraph, and revalidated/reused
the other 236 jobs with their original version metadata. Its three changed job
vectors were refreshed too; see `../../data/processed/refresh_manifest.json`.

The offline regression suite covers all three affected Astera postings, heading
case/punctuation, eligibility conditions, and similarly worded requirements.
It runs in CI and can be run from the repository root:

```bash
uv run --no-sync --project src/api-service python -m pytest -q src/jd-parser/tests
```
