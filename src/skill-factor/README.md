# Skill co-occurrence (experimental)

Given the skills a job posting lists, this library ranks the other skills that
most often appear with them. It is a library with tests. The app shows its
output on each job card and serves it on one experimental API route (see
"In the app" below). No cloud workflow uses it.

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

## In the app

**On the matches page.** Each job card has a "Related skills (experimental)"
line, for example: "Postings that list python, sql, tableau often also list:
spark 42% · git 35% · aws 31%". The API finds the posting's skills in its
requirement quotes with `mentioned_skills`, the function that also prepared the
training data, and adds the three highest-ranked other skills to the card. A
card whose posting lists none of the model's skills (26 for the repository
baseline) has no such line. If
this step fails, the card is shown without the line.

**As an API route.** `src/api-service/skill_predictions.py` also adds two
routes. With the Compose app running, they are under `/api` on the frontend port:

```bash
curl -sS -X POST http://127.0.0.1:8080/api/experimental/skill-predictions \
  -H 'Content-Type: application/json' \
  -d '{"skills": ["Python", "PyTorch"], "top_k": 3}'
```

```json
{"experimental": true, "method": "cooccurrence", "skills": ["python", "pytorch"], "ignored": [],
 "predictions": [{"skill": "tensorflow", "probability": 0.503138},
                 {"skill": "sql", "probability": 0.448866},
                 {"skill": "deep learning", "probability": 0.314831}]}
```

- `skills` in the answer are the request's skills after alias lookup, with the
  same alias patterns that found skills in the postings.
- `ignored` lists request entries that are not among the model's skills.
  A request with no known skill returns HTTP `422`.
- `GET` on the same address lists the model's skills and the hashes of the
  three data files the model was fitted on.

The skill list depends on the catalog: a skill is kept only when at least 7
of the training postings mention it and at least 7 do not. The numbers in this
README, including the 26 skills and the example answer above, are for the
repository baseline. The model fitted on a published release was not evaluated.

The model is fitted in memory at the first request (under one second), from
the postings of the job catalog the cards come from: the repository baseline,
or the published release when `CAREERGRAPH_DATA_STORE` is set. No model file is
stored. A release too small to fit gives no "Related skills" line, and the
routes return HTTP `503`, as they do when the release store cannot be read.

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
- A Vertex AI job and a pipeline exist for this library in an earlier working
  version. They are not part of this branch.
- The route adds NumPy and SciPy to the API image (about 235 MB).
