# Recommender (MS2, v0.8)

The matcher's results for one resume (one `match_result.json` per job), the `jd_requirements`, and the `resume_profile` become one **recommendation report** (`schemas/models.py::RecommendationReport`). The report has:

- **jobs:** ranked. Each job has the matcher's action (apply / reframe / build / needs_review), the required-coverage score, and up to 6 notes. Each note quotes the resume line it is about.
- **show_on_resume:** skills you list but no bullet uses (fix the resume).
- **to_build:** skills and capabilities no resume line shows (learn or get experience).
- Both lists are counted over `jobs_within_reach` (see below).
- **resume_lines** and **citations:** every resume bullet, and every requirement the matcher marked as supported together with the bullets it cited (the "Your resume" tab).

All code, no LLM. The action itself is decided once, by the matcher (`src/matcher/recommend.py`). The recommender explains that action and turns it into concrete next steps.

## Notes

| Type | When | Example |
|---|---|---|
| `reframe` | `partial`: the skill is only in the skills list, it is used but the JD asks for depth, or the LLM saw part of a capability | Proven experience in data engineering, with strong… — SQL is used in E2.1 "wrote ad-hoc SQL for finance" → add scale or results (the job asks for depth); Python is only in your skills list → add a bullet that uses it; dbt ✓ (E1.2). |
| `build` | `insufficient`: no resume line shows it | Distributed data frameworks like Spark (nice to have) — Spark: missing. |
| `review` | eligibility `not_met` or `unknown`, `uncertain` results, soft skills | Please confirm — "Location: San Jose, California"; Your M.S. Data Science ends 2026, so you may no longer be enrolled when the job starts. |

- **One note per JD line.** The parser may cut one sentence into several requirements (skills plus the rest of the sentence). Their results become a single note, so the same sentence is never shown twice. Parts that are fine are marked ✓.
- **Action first.** The note starts with a short label for the requirement (the full text is in the cited requirement), then says what to do, and quotes the resume line.
- **One eligibility note per card.** Every `not_met` reason goes into one "Not eligible" note, and the card shows nothing else (open conditions and gap advice are moot); otherwise every `unknown` reason goes into one "Please confirm" note that quotes the posting.
- **No repeats, no judge failures.** A note text appears once per card; requirements the LLM judge failed on are counted in one "could not be checked automatically" note instead of quoting the failure.
- **Order:**
  1. eligibility
  2. required build, then required reframe, then required review
  3. preferred build, then preferred reframe, then preferred review
  4. soft skills
- **Limit.** Only the first `max_notes` (6) notes are shown; `more_notes` counts the rest.

## Ranking and the two cross-job lists

- **Ranking:**
  1. Jobs the candidate is not eligible for always go last.
  2. Then by action (apply, reframe, needs_review, build).
  3. Then eligibility met before unknown.
  4. Then required coverage, then the share of preferred requirements supported.
- **Required coverage** = (supported + 0.5 × partial) / required requirements. Soft skills are left out, because they never block.
- **`show_on_resume`: you have it, show it.** Named skills that are only in the skills section and no bullet uses them. The fix is one bullet, nothing to learn.
- **`to_build`: you don't have it, learn it or get experience.**
  - Named skills that appear nowhere in the resume.
  - Capabilities the LLM found no evidence for. Soft skills and degree requirements are excluded.
  - When a capability shares its JD line with named skills, its name says so, e.g. "Knowledge of SQL and data modeling fundamentals (besides SQL)", so a covered skill is not presented as missing.
- **Which jobs count:** both lists use only the jobs **within reach**: not ruled out (eligibility is not `not_met`) and at least 50% required coverage. They are listed in `jobs_within_reach`. A Data Engineer posting that a DS student covers 30% of should not fill her "to build" list with ETL tools. Each entry lists its jobs and whether the item is required or preferred there, most required first. The printout says "required in 1 of 2 jobs within reach".
- **Skills read from the JD text (v0.6):** the parser stores most JD lines as free text with no named skill (24 of 3,277 requirements in the 239 stored jobs have one), so the LLM judges them. When the LLM does not find such a line supported, the recommender searches its text for alias-table skills, with the matcher's whole-word search. A skill that is only in the skills section goes to `show_on_resume`. For a line with no evidence at all, a skill that is nowhere in the resume goes to `to_build`, and it replaces the sentence. Fields of work (machine learning, deep learning, NLP, LLM) are not counted as skills. Limit: a skill named only as an example ("e.g. Pandas") counts as asked for. Skill names are shown as the resume spells them, else as the first posting does ("SQL", not the alias table's "sql").
- **What closing a gap would change (v0.7):** a job entry of a capability gap in `to_build` gets `if_closed`, the job's action if the resume fully showed that requirement, when it differs from the action now. The recommender applies the matcher's action policy again with the entry's requirement counted as supported (`action_if`, `mark_if_closed`). It is given only for capability lines, where the gap is the requirement sentence itself. Named skills get none, for two reasons: a skill read from the text of a longer line may not satisfy the line, and a skill requirement that asks for depth or years ("proficiency in SQL", "3+ years of Python") stays partly shown after one bullet that uses the skill (`rules.match_skill`). Before it marks a job, the code checks that the policy with nothing changed gives the saved action; if not, or on any error, the lists are left as they are. It is a what-if under the app's own rules, not a prediction of a hiring decision.
- **Resume lines and citations (v0.8):** `resume_lines` has every bullet of the profile, in resume order. `citations` has one entry per requirement, over all checked jobs, that the matcher marked as `supported` and that cites at least one bullet: the job, the requirement's quote and priority, and the cited bullet ids (`cited_lines`). Soft-skill requirements are left out, as in the coverage, because almost any bullet is cited for them. `partial` results are left out. Limits: a citation is the LLM judge's reading. The code checks that a cited id exists, not that the bullet supports the requirement. One real run (20 jobs, the sample resume) gave 69 citations: 30 with one cited bullet, 22 with two, 17 with three, which is 125 requirement-bullet pairs. One person read 12 random pairs: 7 clear, 2 partly right, 3 loose. The 4 pairs from a requirement with one cited bullet were all clear; the 5 that were partly right or loose all came from requirements with two or three cited bullets. This is why the page shows a requirement with all its cited bullets. Ids of education and experience records are dropped from a citation (1 of the 69 also cited a degree), so the tab can show a bullet as the evidence when the judge also used a record. The counts cover every checked job, also the ones the plan leaves out (ruled out, or needs review). A bullet with few citations is not a weak bullet: few of the checked jobs asked for what it shows.
- **Known limits of the two lists (found in review, not fixed):** an OR group ("Spark or Hadoop") is merged into a single skill before the API removes jobs it does not trust, so the plan can name "Spark" for a job that also accepts Hadoop. A capability that shares its sentence with separately checked skills is labelled "(besides X)" in every job with that sentence, also in a job where X was not checked separately.
- **Merging:** capabilities merge across jobs only when the JD text is identical (e.g. Stripe's "Proficiency with AI tools…" in two postings). An OR group ("Spark or Hadoop") is merged into a single skill it contains ("spark").

## Checks (`validate_report`, run on every report)

- **Inputs belong together:** the same `resume_id` and `job_id`, and every id cited by the matcher exists.
- **Schema:** the report validates against `RecommendationReport`.
- **Cross-job lists:** each entry points at a real result of the right kind (listed-only skill / insufficient) in a job within reach.
- **Every note cites a requirement**, and at least one cited requirement fits the note type:
  - build → insufficient
  - reframe → partial
  - review → not_met / unknown / uncertain
- **Every resume id a note cites exists.**

## Run

```bash
cd src/recommender
uv run --extra dev pytest -q              # 16 offline tests
uv run run_fixtures.py --offline          # 13 test resumes x 5 labeled jobs, matcher without LLM
uv run run_fixtures.py                    # uses the matcher's live results in ../matcher/out/fixtures

# one resume, from match.py outputs
uv run report.py --resume path/to/resume_profile.json --matches path/to/match_out/ \
                 --jd ../../data/labels/jd_requirements/ --out out/report.json
```

## Not in v0.1 (planned)

- **LLM wording for reframe notes.** The LLM rewrites only an existing bullet; code then rejects any new skill, number or employer that is not in the original.
- **RAG retrieval of jobs for a resume (pgvector / embeddings).** This replaces "match against every job".
- **A `strength` note type** for well-supported requirements to highlight. This would change the schema.
