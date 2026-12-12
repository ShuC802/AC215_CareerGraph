# Skill co-occurrence (experimental)

Given the skills a job posting lists, this library ranks the other skills that
most often appear with them. It is a library with tests. The app shows its
output on each job card and serves it on one experimental API route (see
"In the app" below). The model is retrained and checked automatically, and it is
shown only while it passes its validation gate (see "ML workflow" below).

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

## ML workflow: retrain, evaluate, gate, deploy

The model has no stored file. It is fitted from a set of job postings in under
a second, so "retraining" is a new fit, and "deployment" is the API serving the
new fit. One function, `gate()` in `skill_factor/gate.py`, runs four steps on
one set of postings:

| Step | What it does |
|---|---|
| Preprocess | Finds the skills in each posting with the alias patterns, removes exact duplicate postings |
| Train | Fits both methods inside employer-grouped cross-validation (3 seeds x 5 folds) |
| Evaluate | Hides half the skills of each held-out posting and scores the predictions: Recall@3 and masked log loss |
| Gate | Compares the co-occurrence model with the frequency baseline, using the thresholds below |

**Thresholds** (all must hold; constants at the top of `gate.py`):

| Check | Threshold | Repository postings today |
|---|---|---|
| `postings`: unique postings | at least 100 | 232 |
| `recall_at_3_gain`: Recall@3, co-occurrence minus frequency | the whole 95% interval is above 0 | `+0.0592` (`+0.0410` to `+0.0782`) |
| `masked_log_loss_change`: log loss, co-occurrence minus frequency | the whole 95% interval is below 0 | `-0.0295` (`-0.0364` to `-0.0229`) |

The intervals come from resampling employers. In words: the model is served
only when it is better than counting how common each skill is, on both metrics,
with 95% confidence. There is no fixed Recall@3 floor, because that number
depends on how many skills the alias table knows (a longer alias table makes
the task harder for both methods), while the gain over the baseline does not.

**What starts it, and what a fail does:**

| Trigger | Where it runs | On a fail |
|---|---|---|
| A change to the code or the repository data (every push and pull request) | CI job "ML workflow: retrain and validate the skill model" (`.github/workflows/ci.yml`), on the repository postings | The job fails. `cd.yml` needs CI to pass, so nothing is built or deployed |
| New data: a new job release | The API, at the first request after it loads the release (`validation()` in `src/api-service/skill_predictions.py`), on that release's postings; about 3 seconds, once per release | No "Related skills" line on any card, and the prediction route returns HTTP `503`. The rest of the app is not affected |

The report (every check, the scores, the hashes of the data files) is in the CI
run summary and the `skill-model-report` artifact, and for the running app at
`GET /experimental/skill-predictions` (`served`, `validation`), also when the
model failed. A crash during the check counts as a fail.

```bash
PYTHONPATH=src/skill-factor uv run --no-sync --project src/skill-factor python -m skill_factor gate
```

The command prints the report and exits with code 1 on a fail.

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
- `GET` on the same address says whether a model is served (`served`), gives
  the validation report (`validation`), and lists the model's skills and the
  hashes of the three data files the model was fitted on.

The skill list depends on the catalog: a skill is kept only when at least 7
of the training postings mention it and at least 7 do not. The numbers in this
README, including the 26 skills and the example answer above, are for the
repository baseline. The model fitted on a published release is evaluated by
the gate when the API loads that release; its scores are in the `GET` answer
and in the "Related skills" section of each job card.

The model is checked and then fitted in memory at the first request, from
the postings of the job catalog the cards come from: the repository baseline,
or the published release when `CAREERGRAPH_DATA_STORE` is set. No model file is
stored. A release whose model fails the gate, or that is too small to check,
gives no "Related skills" line, and the `POST` route returns HTTP `503`. Both
routes return `503` when the release store cannot be read.

## Files

| File | Contents |
|---|---|
| `skill_factor/models.py` | The two methods, and a bundle that maps skill names to ranked predictions |
| `skill_factor/data.py` | Skill extraction, duplicate removal, employer-grouped splits, hidden-entry test cases |
| `skill_factor/evaluate.py` | Scoring, tuning, cross-validation, the paired comparison |
| `skill_factor/gate.py` | The validation gate: thresholds, decision, report |

## Limits

- 232 postings and 26 skills is a small dataset. Python and SQL dominate it.
- The numbers measure agreement with what postings mention. Nothing here shows
  that the predictions improve résumé matching.
- Two logistic factor models were also tested. Neither gave a clear gain over
  counting, so they are not included.
- The folder name `skill-factor` is left over from that earlier work.
- The gate compares the model with a simple baseline on the same postings. It
  does not show that the "Related skills" line helps a job seeker.
- The API checks each release in the pod that loads it, so two pods each run
  the check once. A release is small, so the check is not a separate cloud job.
- A Vertex AI job and a pipeline exist for this library in an earlier working
  version. They are not part of this branch.
- The route adds NumPy and SciPy to the API image (about 235 MB).
