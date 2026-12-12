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
  seen only a few times have little effect. A weight (`pos_weight`, chosen
  inside the training data) sets how much the listed skills move a prediction
  away from the skill's overall rate.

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
Recall@3 is the share of a posting's hidden skills that are among the top 3
predictions, averaged over the postings that have a hidden skill.

Two cases are scored. They differ in what the model is told about the half
that is not hidden:

- **Served case** (what the app does, and what the validation gate scores): the
  model is told only the skills the posting lists. Every other skill is
  unknown. A case with no listed skill left is dropped, because the app shows
  no prediction for it.
- **Absent skills known:** the model is also told which of the non-hidden
  skills the posting does not mention. The app never has this information.

| Case | Method | Masked log loss (lower is better) | Recall@3 |
|---|---|---:|---:|
| Served | Frequency | 0.2205 | 0.5327 |
| Served | Co-occurrence | 0.2167 | 0.5840 |
| Absent skills known | Frequency | 0.2784 | 0.6167 |
| Absent skills known | Co-occurrence | 0.2466 | 0.6795 |

Paired difference, co-occurrence minus frequency, with a 95% interval from
resampling employers:

| Case | Log loss | Recall@3 |
|---|---|---|
| Served | `-0.0038` (`-0.0076` to `+0.0001`) | `+0.0513` (`+0.0347` to `+0.0686`) |
| Absent skills known | `-0.0317` (`-0.0381` to `-0.0254`) | `+0.0628` (`+0.0446` to `+0.0822`) |

So in the served case the model ranks clearly better than the baseline, and
its probabilities are about as accurate as the baseline's. The larger log-loss
gain in the second case comes from information the app does not have.

Without `pos_weight` (the model as it was until Dec 11, 2026) the served-case
probabilities were not better than the baseline's on this data (`+0.0016`,
`-0.0043` to `+0.0076`), and on the longer alias table of the
`migration/v5-pipeline` branch (60 skills) they were worse (`+0.0052`,
`+0.0009` to `+0.0095`). With `pos_weight` the same check on that branch's
data gives `-0.0033` (`-0.0060` to `-0.0008`) for log loss and `+0.0383`
(`+0.0260` to `+0.0505`) for Recall@3.

The intervals describe these fitted folds. They do not include the variation
from fitting again on other data, so they are a little too narrow as a
statement about a future fit.

## ML workflow: retrain, evaluate, gate, deploy

The model has no stored file. It is fitted from a set of job postings in under
a second, so "retraining" is a new fit, and "deployment" is the API serving the
new fit. One function, `gate()` in `skill_factor/gate.py`, runs four steps on
one set of postings:

| Step | What it does |
|---|---|
| Preprocess | Finds the skills in each posting with the alias patterns, removes exact duplicate postings |
| Train | Fits both methods inside employer-grouped cross-validation (3 seeds x 5 folds); hyperparameters are chosen inside each training part |
| Evaluate | Scores the served case (see "Evaluation"): Recall@3 and masked log loss on held-out postings |
| Gate | Compares the co-occurrence model with the frequency baseline, using the thresholds below |

**Thresholds** (all must hold; constants at the top of `gate.py`):

| Check | Threshold | Repository postings today |
|---|---|---|
| `postings`: unique postings | at least 100 | 232 |
| `employers`: employers with a posting that Recall@3 can be scored on | at least 30 | 96 |
| `recall_at_3_gain`: Recall@3, co-occurrence minus frequency | the whole 95% interval is above 0 | `+0.0513` (`+0.0347` to `+0.0686`) |
| `masked_log_loss_change`: log loss, co-occurrence minus frequency | fails when the whole 95% interval is above 0 | `-0.0038` (`-0.0076` to `+0.0001`) |

Why these: the job card shows a top-3 list, so the model must rank better than
counting how common each skill is, with 95% confidence. The card also shows
probabilities, so they must not be clearly worse than the baseline's. The two
data floors are there because the intervals come from resampling employers and
mean little with few of them. There is no fixed Recall@3 floor: that number
falls when the alias table knows more skills (0.58 with 26 skills, 0.37 with
60), because there are more wrong skills to rank. A number that cannot be
computed fails its check.

**How these rules came about (read this before you rely on the pass).** The
first version of the gate (Dec 11, 2026) scored the "absent skills known" case
and required the log-loss interval to be below 0. A review showed that this is
not the case the app serves. In the served case that first rule fails on the
repository postings (the interval ends at `+0.0001`). The log-loss rule was
then changed to "not clearly worse", and `pos_weight` was added to the model.
Both choices were made while looking at the same 232 postings that CI scores,
and the `migration/v5-pipeline` check uses those postings with another alias
table. So the pass in CI is not independent evidence for these choices. The
first independent check is a published job release: read `served` and
`validation` at `GET /experimental/skill-predictions` on the running app.

**What starts it, and what a fail does:**

| Trigger | Where it runs | On a fail |
|---|---|---|
| A change to the code or the repository data (every push and pull request) | CI job "ML workflow: retrain and validate the skill model" (`.github/workflows/ci.yml`), on the repository postings | The job fails. `cd.yml` needs CI to pass, so nothing is built or deployed |
| New data: a new job release | The API, at the first request after it loads the release (`validation()` in `src/api-service/skill_predictions.py`), on that release's postings; about 3 seconds, once per release | No "Related skills" line on any card, and the prediction route returns HTTP `503`. The rest of the app is not affected |

The report (every check, the scores, the hashes of the data files) is in the CI
run summary and the `skill-model-report` artifact, and for the running app at
`GET /experimental/skill-predictions` (`served`, `validation`), also when the
model failed. Postings that cannot be evaluated (for example too few to make
the folds) give a failed report with the reason.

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
line, for example: "Postings that list python, sql, tableau, a/b testing,
snowflake, airflow often also list: spark 30% · git 21% · aws 21%". The API finds the posting's skills in its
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
 "predictions": [{"skill": "sql", "probability": 0.492823},
                 {"skill": "tensorflow", "probability": 0.326009},
                 {"skill": "deep learning", "probability": 0.220169}]}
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
- The gate scores the fitting method with cross-validation; it does not score
  the served model itself. The two fits differ. In cross-validation the
  vocabulary is chosen on about 80% of the postings, and the model is fitted
  again on that 80% after the hyperparameters are chosen. The served model
  takes its vocabulary from a 70% training part, chooses hyperparameters on a
  15% part, and is not fitted again; the last 15% is not used. A single 15%
  test part (35 postings here) is too small for a gate.
- Inside a cross-validation fold, the vocabulary is chosen on the whole
  training part of the fold, which includes the postings later used to choose
  hyperparameters. No test posting is involved.
- A check that fails because of a passing error (for example a file that could
  not be read) is remembered until the API restarts.
- The API checks each release in the pod that loads it, so two pods each run
  the check once. A release is small, so the check is not a separate cloud job.
- A Vertex AI job and a pipeline exist for this library in an earlier working
  version. They are not part of this branch.
- The route adds NumPy and SciPy to the API image (about 235 MB).
