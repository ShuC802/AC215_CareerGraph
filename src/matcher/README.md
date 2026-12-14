# Matcher

Match a resume to jobs, rank the results, and recommend **apply**, **reframe**, **build**, or **needs_review**.

- **Input:** `resume_profile.json` + independent `preferences.json` + raw `job.json` + `jd_requirements.json`
- **Output:** `match_result.json` per job + `ranking.json`

## What gets checked

| Requirement | Checked by |
|---|---|
| Degree, experience, enrollment, location, availability | Code |
| Skills | Code + `data/aliases.json` |
| Capabilities and other unresolved clauses | LLM, once per job |

Each requirement gets a status, reason, and resume evidence where applicable.

**Skills**

- Direct use in a bullet → `supported`. A skill listed only in Skills gets `insufficient` with `listed_only` credit. No evidence → `insufficient`.
- Depth (e.g. “expert”) requires quantified job/internship use or 2+ years of full-time use. Otherwise: `partial`. Projects do not prove depth.
- For up to two years of experience with a skill, internships and projects count. Longer requirements count only full-time or contract roles with bullets using the skill.
- For “Python or R,” the best match wins.
- Alias matching uses `data/aliases.json` and whole phrases. “Apache Spark” matches “Spark”. The matcher keeps “PySpark” separate and recognizes common singular and plural forms such as “data pipeline” and “data pipelines”.
- When a skill is absent by name, the judge checks for equivalent work. Database storage alone can show related experience but does not establish SQL query skills. Data collection alone does not establish econometrics experience.

**Eligibility**

- Check each allowed degree/experience path. Only full-time/contract roles count.
- If passing depends on an untyped role with a regular-job title, return `unknown`.
- In-progress degrees do not count; current-year graduation without a month is `unknown`.
- Lines the parser left unresolved are checked against education first: degree level, field of study, a
  `0–N years` minimum, and a stated graduation window. Anything else (location, start date, GPA, a degree
  line with extra conditions) stays `unknown`, and its reason quotes the posting so the user knows what to confirm.

**LLM safeguards**

Each judgment can cite up to three evidence IDs. The matcher removes invalid IDs and flags unsupported claims. Missing or duplicate judgments get one retry. The recommender groups remaining failures in one “could not be checked automatically” note. The judge sees a separate list of Skills entries and the skills already checked by code. It treats resume and job text as data.

## Recommended action

First matching rule wins. Soft skills (identified by code) and `unknown` eligibility become nonblocking notes.

| Condition | Action |
|---|---|
| Eligibility `not_met` | `needs_review` |
| Required technical result `insufficient` | `build` |
| Required technical result `uncertain` | `needs_review` |
| Required result `partial` | `reframe` |
| Otherwise | `apply` |

Rank by action → eligibility → required coverage → preferred coverage. Coverage: `supported` = 1; `partial` = ½. Notes cite evidence.

## Run

```bash
cd src/matcher
uv run --extra dev pytest -q
uv run run_fixtures.py --offline  # 13 resumes × 5 labeled jobs, conservative alias expectations

# Live: configure ../../.env from ../../.env.example
# or set OPENAI_BASE_URL / OPENAI_MODEL; authenticate with gcloud ADC
uv run match.py --resume path/to/resume_profile.json --preferences ../../schemas/examples/preferences.json --jobs ../../data/jobs/job.json --jd ../../data/labels/jd_requirements/ --out out/

# Evaluate the judge
uv run run_fixtures.py --workers 1
uv run eval_judge.py
```

`uv` installs dependencies. The matcher filters jobs by independent preferences before judging any requirements. `--jd` accepts JSON, JSONL, or a folder. `--as-of` defaults to today; set a date for reproducibility. Responses are cached in `.cache/`.

Stalled run: `uv run --project . ../../shared/check_vertex.py`.

Docker, from the repo root: `docker build -f src/matcher/Dockerfile -t careergraph-matcher .` Defaults to offline fixtures.

## Validation and test data

Validation checks the schema, requirement coverage, citations, priorities, and evidence types. `supported`/`met` require evidence; `insufficient`/`not_met` cite none.

**Historical judge evaluation (before v2):** gpt-oss-20b at default effort scored 70% exact agreement, 96% defensible judgments, and 2% over-claims across 54 hand labels and 5 jobs (October 2026; first-pass team review). These are not v2 validation results.

| Data | Path |
|---|---|
| 13 synthetic resumes | `tests/profiles/` |
| 54 judge labels | `tests/judge_gold.json` |
| 5 hand-labeled jobs; also JD-parser gold data | `data/labels/jd_requirements/` |
| 78 checked code statuses, as of 2026-10-15 | `tests/expectations.json` |

### Compare matching with and without retrieved context

`eval_rag.py` runs the seven labeled resume/job pairs in both modes against the
same 54 reference judgments. It keeps the original hand-labeled requirements,
model, and date fixed, retrieves real source chunks from the prepared pgvector
index, and alternates which mode runs first. These historical requirement IDs
differ from the current parser output: this measures context's effect on the
judge, not production-parser accuracy or shortlist recall.

From the repository root, after completing the [RAG setup](../retrieval/README.md#chunk-context-with-pgvector):

```sh
docker compose -f compose.yaml -f compose.local.yaml -f compose.rag.yaml run --build --rm -v ./data/labels:/app/data/labels:ro api python src/matcher/eval_rag.py --out /app/runtime/rag-eval --workers 2
```

Use a new output directory for each run. The evaluator saves its input hashes,
execution order, retrieved chunks, both sets of matches, call/cache telemetry,
and `report.json`. Uncached runs make five query-embedding calls and normally
14 matcher calls; retries can add calls. The report separates exact/acceptable
agreement, overclaims, other disagreements, and paired changes. The small,
correlated sample and first-pass labels do not establish general accuracy or
statistical improvement; one sample per mode also includes model variability.

## Limits

- No implied skills: “scikit-learn” does not imply “Python.”
- Unusual enrollment wording may return `unknown`.
- Unknown names can still match the same raw spelling; unmatched variant names are missed. The conservative v0.5 alias policy and contextual matching remain under review.
