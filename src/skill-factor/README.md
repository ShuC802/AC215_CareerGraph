# Skill co-occurrence (experimental)

Given the skills a job posting lists, this library ranks the other skills that
most often appear with them. It is a standalone library with tests. It is not
connected to the app, the API, or any cloud workflow yet.

## Method

- **Frequency baseline:** how often each skill appears across postings. It
  ignores the other skills in the posting.
- **Co-occurrence model:** for every pair of skills, how often they appear in
  the same posting. Each skill a posting has raises or lowers the odds of every
  other skill. Counts are smoothed toward the skill's overall rate, so pairs
  seen only a few times have little effect.

A skill can be marked present, absent, or unknown. Unknown skills are the ones
being predicted; they are never treated as absent.

## Data

232 unique postings (239 before removing exact duplicates) from
`data/jobs/job.json`. Skills are found with the alias patterns in
`data/aliases.json`, applied to the requirement quotes in
`data/processed/jd_requirements.jsonl`. The vocabulary is the 26 skills with at
least 7 mentions in the training part.

"Absent" means "not mentioned in the posting", which is weaker than "not needed".

## Evaluation

For each held-out posting, half of the skills are hidden and then predicted
from the rest. Splits are grouped by employer, so no employer is in both the
training and the test part. Results are from 3 seeds of 5-fold cross-validation.

| Method | Masked log loss (lower is better) | Recall@3 |
|---|---:|---:|
| Frequency | 0.2784 | 0.6167 |
| Co-occurrence | 0.2489 | 0.6759 |

Paired difference, co-occurrence minus frequency, with a 95% interval from
resampling employers: log loss `-0.0295` (`[-0.0364, -0.0229]`); Recall@3
`+0.0592` (`[+0.0410, +0.0782]`).

## Run

From the repository root:

```bash
uv sync --locked --project src/skill-factor --group dev --python 3.12
uv run --no-sync --project src/skill-factor python -m pytest -q src/skill-factor/tests
PYTHONPATH=src/skill-factor uv run --no-sync --project src/skill-factor python -m skill_factor
```

The last command runs the full evaluation in a few seconds and prints the
numbers above as JSON.

## Files

| File | Contents |
|---|---|
| `skill_factor/models.py` | The two methods, and a bundle that maps skill names to ranked predictions |
| `skill_factor/data.py` | Skill extraction, duplicate removal, employer-grouped splits, hidden-entry test cases |
| `skill_factor/evaluate.py` | Scoring, tuning, cross-validation, the paired comparison |

## Limits

- 232 postings and 26 skills is a small dataset. Python and SQL dominate it.
- The numbers measure agreement with what postings mention. Nothing here shows
  that the predictions improve résumé matching.
- Two logistic factor models were also tested. Neither gave a clear gain over
  counting, so they are not included.
- The folder name `skill-factor` is left over from that earlier work.
- A Vertex AI job, a pipeline, and an API route exist for this library in an
  earlier working version. They are not part of this branch.
