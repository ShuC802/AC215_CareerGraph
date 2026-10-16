# Matcher (MS2)

`resume_profile.json` + `jd_requirements.json` → `match_result.json` (one per job) + `ranking.json`.

Every requirement gets a status and the resume ids that support it. Code makes every decision it can; the LLM only judges free-text capabilities, and code checks everything the LLM returns.

## Routing: which judge decides each requirement

| Requirement | Decided by | Statuses |
|---|---|---|
| Eligibility with degree + years paths (e.g. "MS + 2 yrs or BS + 3 yrs") | code (`rules.match_degree_years`) | met / not_met / unknown |
| Eligibility the parser left unresolved (enrollment, location, availability) | code (`rules.match_unresolved_eligibility`) | met / not_met / unknown |
| Skill with `skills_any_of` | code + alias table (`rules.match_skill`) | supported / partial / insufficient |
| Capabilities and other unresolved clauses | LLM judge (`judge.py`), one call per job | supported / partial / insufficient / uncertain |

### Skill rules (alias table `data/aliases.json`)
- A bullet uses the skill (extracted skill, or the alias spelled in the bullet text) → **supported**, cites the bullet.
- The job asks for depth ("proficiency", "strong", "fluency", "expert", …) → capped at **partial**: a bullet shows use, not depth.
- "N+ years of X" → **supported** only if full-time/contract roles whose bullets use X add up to N years.
- Only in the skills section → **partial** (`listed_only`).
- Otherwise → **insufficient**. For "Python or R", the best alternative wins.

### Degree + years rules
- Only `full_time` and `contract` roles count. Internships, research, part-time and TA/student roles are excluded.
- A role with no stated type and a regular-job title ("Data Scientist") counts as **maybe**. If the path is reached only with maybe-years, the result is **unknown**.
- Degrees still in progress do not count. A degree ending in the current year with no month (e.g. "2026") gives **unknown**.
- "Present" and enrollment are evaluated at `--as-of` (default: today).

### LLM judge (`judge.py`)
- **Input:** the requirement texts plus numbered resume lines (ED / E / E.n / P.n ids).
- **Output:** per requirement, a `status`, up to 3 `evidence_ids` and a short `reason`.
- **Shared JD lines:** when a capability shares its JD line with skill requirements (e.g. "strong SQL, Python, dbt"), the prompt marks those skills `[checked separately: ...]` so they are not judged twice.
- **Prompt rules (v0.2):** "AI tools" means assistants (ChatGPT, Copilot), not ML libraries; employer facts (company stage, industry) are uncertain unless written.
- **Code checks on the output:**
  - unknown ids are dropped;
  - "supported" or "partial" without a valid id becomes **uncertain**;
  - "insufficient" never cites evidence;
  - a missing or duplicate judgment triggers one retry with the problem list; anything still missing becomes **uncertain**.
- Resume and job text are passed as data, not instructions (the prompt-injection test resume 06 covers this).

## Recommendation (code, `recommend.py`)

The action is decided by these rules, applied in order:

1. Eligibility **not_met** → `needs_review` (a degree cannot be built quickly).
2. A required technical result is **insufficient** → `build`.
3. A required technical result is **uncertain** → `needs_review`.
4. Any required result is **partial** → `reframe`.
5. Otherwise → `apply`.

Two cases never block an action:
- **Soft skills.** They are hard to show on a resume and become a note instead. Code decides what is soft (`judge.is_soft`, a word list: communication, collaboration, cross-functional, passion, attention to detail, …), not the LLM: in v0.1 the LLM labeled technical requirements such as "building self-service tooling" as soft, which hid real gaps.
- **Eligibility unknown.** It becomes a "please confirm yourself" note.

Every note cites requirement and resume ids. Jobs are ranked by:
1. action;
2. eligibility;
3. required coverage (supported + ½ partial);
4. preferred coverage.

## Validation (`validate_match`, runs on every result)

- Schema check: `schemas/models.py`, plus `check_citations` (every cited id exists, every requirement has a result).
- No duplicate results.
- Each result's priority matches the requirement's priority.
- A supported or met result has evidence; an insufficient or not_met result cites none.
- `evidence_type` agrees with `evidence_ids`.

## LLM judge evaluation (54 hand-labeled judgments, 5 jobs, Oct 2026)

| Setting | strict match | lenient match | over-claims |
|---|---|---|---|
| gpt-oss-20b, `reasoning_effort=low` | 63% | 85% | 11% |
| gpt-oss-20b, default effort (**used**) | 70% | 96% | 2% |

- **strict:** the judge gave exactly the gold label. **lenient:** the gold label or another label a reviewer could defend.
- **over-claim:** the judge said more than the resume shows. This is the worst error, because it hides a gap from the user.
- **Main remaining error:** the judge says supported where gold is partial, mostly on soft requirements (9 of 22 partial labels). Soft requirements never block a recommendation, so this rarely changes the action.
- **Labels:** in `tests/judge_gold.json`, first-pass reviewed by the team.
- **Re-run:** `uv run run_fixtures.py --workers 1`, then `uv run eval_judge.py`.

## Run

```bash
cd src/matcher
# uv reads pyproject.toml and installs the dependencies into .venv on the first run
uv run --extra dev pytest -q                      # 66 offline tests, no LLM
uv run run_fixtures.py --offline                  # 13 test resumes x 5 labeled jobs, checks tests/expectations.json

# live LLM judge: copy ../../.env.example to ../../.env once (or set OPENAI_BASE_URL / OPENAI_MODEL); gcloud ADC for the token
uv run run_fixtures.py --workers 1                # writes out/fixtures/<resume>/<job>.json
uv run eval_judge.py                              # LLM judge vs hand labels (tests/judge_gold.json)
uv run ../../shared/check_vertex.py               # if a run hangs: is it the token or Vertex?
uv run match.py --resume path/to/resume_profile.json --jd ../../data/labels/jd_requirements/ --out out/
```

`--jd` accepts one `.json`, a `.jsonl` (one job per line), or a folder. Pass `--as-of 2026-10-15` for reproducible dates. LLM answers are cached in `.cache/`, so re-runs are free.

Docker (from the repo root): `docker build -f src/matcher/Dockerfile -t careergraph-matcher .` The default command is the offline fixture run.

## Test data

- `tests/profiles/`: 13 synthetic test resumes (no real people). 01-08 come from `resume-extractor` v0.2; 09-13 were written to fit specific jobs and are hand-labeled for now (Vertex was throttled).
- `tests/judge_gold.json`: 54 hand labels for LLM judgments (first-pass review); `eval_judge.py` reports strict/lenient agreement and over-claims.
- `data/labels/jd_requirements/`: 5 real job posts from Jasper's snapshot `snap_2026-10-14`, hand-labeled (`parser_version: hand-labeled-v1`). They also serve as the gold set for the JD parser.
- `tests/expectations.json`: 77 hand-checked statuses for the code-routed requirements, as of 2026-10-15.

## Known limits (v0.1)

- **No skill implication.** "scikit-learn" does not imply "Python"; only what is written counts.
- **Rule-based enrollment wording.** Unusual phrasings fall back to "unknown" (please confirm).
- **Alias table only, no embeddings yet.** Synonyms missing from `aliases.json` are missed; the RAG/embedding step is planned next.
