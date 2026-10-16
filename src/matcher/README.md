# Matcher (MS2)

Compare a resume with job requirements and recommend **apply**, **reframe**, **build**, or **needs_review**.

**Input:** `resume_profile.json` + `jd_requirements.json`  
**Output:** `match_result.json` per job + `ranking.json`

Code checks eligibility and skills. An LLM judges free-text capabilities once per job. Each requirement gets a status, reason, and supporting resume IDs where applicable.

## Matching rules

| Requirement | How it is checked |
|---|---|
| Degree + experience | Code checks each allowed path, such as MS + 2 years or BS + 3 years. |
| Enrollment, location, availability | Code checks eligibility left unresolved by the parser. |
| Skills | Code checks aliases in `data/aliases.json` and evidence of use. |
| Capabilities and other unresolved clauses | LLM judges the requirement against numbered resume lines. |

**Skills:** use in a bullet → `supported`; listed only → `partial`; no match → `insufficient`. Depth claims such as “expert” are capped at `partial`. “N+ years of X” requires N years in full-time or contract roles using X. For alternatives such as “Python or R,” the best match wins.

**Degree + years:** only full-time and contract roles count. Untyped roles with regular-job titles count as possible experience; if those years are needed, the result is `unknown`. In-progress degrees do not count. A graduation year matching the current year without a month is `unknown`. Dates use `--as-of` (default: today).

**LLM checks:** at most 3 evidence IDs per judgment; invalid IDs are dropped. `supported` or `partial` without valid evidence becomes `uncertain`; `insufficient` cites nothing. Missing or duplicate judgments get one retry; remaining gaps become `uncertain`.

Skills checked by code are marked separately in the prompt. “AI tools” means assistants, not ML libraries. Unstated employer facts are `uncertain`. Resume and job text are treated as data, not instructions.

## Recommendations

First matching rule wins:

| Condition | Action |
|---|---|
| Eligibility `not_met` | `needs_review` |
| Required technical result is `insufficient` | `build` |
| Required technical result is `uncertain` | `needs_review` |
| Any required result is `partial` | `reframe` |
| Otherwise | `apply` |

Soft skills and `unknown` eligibility become notes and never block an action. Code identifies soft skills using a word list.

Jobs rank by action, eligibility, required coverage, then preferred coverage. Coverage counts `supported` as 1 and `partial` as ½. Notes cite requirement and resume IDs.

## Run

```bash
cd src/matcher
# uv installs dependencies on first run
uv run --extra dev pytest -q       # 66 offline tests
uv run run_fixtures.py --offline    # 13 resumes × 5 jobs

# Live runs: configure ../../.env from ../../.env.example
# (or set OPENAI_BASE_URL / OPENAI_MODEL); use gcloud ADC for auth
uv run match.py --resume path/to/resume_profile.json --jd ../../data/labels/jd_requirements/ --out out/

# Evaluate the LLM judge
uv run run_fixtures.py --workers 1
uv run eval_judge.py
```

`--jd` accepts JSON, JSONL, or a folder. Use `--as-of 2026-10-15` for reproducible dates. LLM responses are cached in `.cache/`. If a run hangs: `uv run ../../shared/check_vertex.py`.

Docker, from the repo root:

```bash
docker build -f src/matcher/Dockerfile -t careergraph-matcher .
```

Default command: offline fixtures.

## Validation and results

Every result is checked against `schemas/models.py`: one result per requirement, valid citations, matching priorities, and consistent evidence types. `supported`/`met` require evidence; `insufficient`/`not_met` cite none.

**Judge evaluation: 54 hand-labeled judgments across 5 jobs, October 2026.**

| gpt-oss-20b setting | Exact label | Defensible label | Over-claims |
|---|---|---|---|
| Low reasoning effort | 63% | 85% | 11% |
| Default effort (used) | 70% | 96% | 2% |

Labels have had a first-pass team review. The main remaining error is rating `partial` as `supported`, mostly for soft skills; it rarely changes the action.

| Test data | Location |
|---|---|
| 13 synthetic resumes: 01–08 extracted with v0.2; 09–13 hand-labeled | `tests/profiles/` |
| 54 judge labels | `tests/judge_gold.json` |
| 5 hand-labeled jobs from `snap_2026-10-14`; also JD-parser gold data | `data/labels/jd_requirements/` |
| 77 hand-checked code statuses, as of 2026-10-15 | `tests/expectations.json` |

## Known limits

- Skills must be explicit: “scikit-learn” does not imply “Python.”
- Unusual enrollment wording may return `unknown`.
- Missing aliases are missed; embeddings/RAG are planned.
