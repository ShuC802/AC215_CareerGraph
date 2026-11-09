# Line classifier (MS3)

**Question:** is this line of a job description worth checking against a resume? (1 = yes, 0 = no)

The rule JD parser passes many lines to the matcher that should not be compared with a resume (headings,
benefits, legal text, company values, soft skills). On our human-reviewed test set, **45% of the lines the
parser keeps are not requirements**. This classifier filters them out before matching.

## Data and labels

| Step | Script | Output (`data/labels/lines/`) |
|---|---|---|
| 1. Split the 239 snapshot JDs into lines; record the rule parser's decision (baseline); split by job into train / val / test | `export_lines.py` | `lines.jsonl` (9,088 lines) |
| 2. Label rules (phase 1: binary, lenient) | `LABELING_GUIDE.md` | `line-guide-v2` |
| 3. Test set: 36 jobs, 1,441 lines, **drafted by Claude, reviewed line by line by a team member** | `make_label_sheet.py` (optional blind sheets) | `test_draft.csv` (`label_human` = gold) |
| 4. Extra training jobs from Jasper's 3,802-job pool: clean, de-duplicate, remove overlap with the snapshot, sample 300 | `export_extra_lines.py` | `extra_lines.jsonl` (11,833 lines), `extra_jobs.json`, `extra_summary.txt` |
| 5. LLM labels for every line (gpt-oss-120b on Vertex, one call per job, cached) | `label_llm.py` | `labels_llm.jsonl` |
| 6. Fix: re-ask lines under "preferred / bonus / nice to have" headings with a reminder of the rule | `relabel_preferred.py` | `labels_llm_fix.jsonl` (overrides), `preferred_fix_review.csv` |

**Label rule (summary):** 1 = technical requirements (tools, methods, education, GPA, years, concrete experience types,
named spoken languages, tech-stack lists), **required or preferred**, and explicitly worded eligibility (enrollment,
graduation window, location / on-site days, work authorization, start date, duration, full-time). 0 = headings,
company text, benefits, pay, legal, duties, fragments, soft skills, attitudes, vague conditions. When in doubt, 0.

**Leakage control.** Splits are by job. Extra jobs are used for training only and are removed if they share an ATS id,
company + title, or near-duplicate text (8-word shingle Jaccard >= 0.5) with any snapshot job. The test set is never
used for training or model selection; it was evaluated once for the final comparison below.

**Two data problems found and fixed.**
- *HTML in the pool:* 2,318 Greenhouse descriptions were double-escaped, so after one unescape they still held tags
  (`<p>`, `<li>`); the first model learned `<li>` as a feature. `export_extra_lines.py` strips them (extra-export-v2).
- *Preferred sections labeled 0:* the LLM often labeled whole "Bonus points" sections 0 despite the rule.
  Re-asking those lines (192 jobs, 2,202 lines) raised the LLM labels' test F1 from 0.903 to 0.939 (table below).

## Model

TF-IDF (word 1-2 grams + character 3-5 grams) of the line, TF-IDF of its section heading, and simple features
(heading, bullet, ends with a colon, digits, length), fed to logistic regression (balanced class weights, C = 4).
No API calls at inference.

- Trained on LLM labels: train split + 300 extra jobs (18,076 lines), with the preferred-section fix.
- Decision threshold chosen on val: best precision with val recall >= 0.85 (threshold 0.61).

## Results

**Feature ablation** (grouped 5-fold CV on train, C = 4): all within noise, so we keep the simplest set.

| Features | CV F1 (mean ± std) |
|---|---|
| **text + heading + simple (selected)** | **0.872 ± 0.021** |
| + context (section kind, position) | 0.870 ± 0.028 |
| + context + parser's regex cues | 0.877 ± 0.028 |
| + context + cues + parser decision | 0.874 ± 0.029 |

**Learning curve** (val F1, cleaned extra data, before the preferred fix): 0 extra jobs 0.852, 100 → 0.873,
200 → 0.876, 300 → 0.877. Gains flatten after ~100 jobs: more of the same data helps little; the next step is a
stronger model, not more labels.

**Held-out test set** (1,441 lines, 36 jobs, 331 positive; 95% intervals by resampling jobs):

| System | Precision | Recall | F1 [95% CI] | Kept, not a requirement | Requirements missed |
|---|---|---|---|---|---|
| Rule parser (baseline) | 0.545 | 0.843 | 0.662 [0.614, 0.717] | 233 | 52 |
| LLM labels (teacher) | 0.919 | 0.888 | 0.903 [0.870, 0.944] | 26 | 37 |
| LLM labels + preferred fix | 0.929 | 0.949 | 0.939 [0.918, 0.959] | 24 | 17 |
| Classifier, snapshot train only | 0.841 | 0.909 | 0.874 [0.841, 0.913] | 57 | 30 |
| Classifier, + preferred fix | 0.847 | 0.918 | 0.881 [0.849, 0.923] | 55 | 27 |
| **Classifier, + fix + 300 extra jobs (selected)** | **0.897** | **0.918** | **0.907 [0.888, 0.929]** | **35** | **27** |

Paired job-level bootstrap (F1 difference, 95% CI): selected vs baseline +0.245 [+0.195, +0.294];
selected vs snapshot-only classifier +0.034 [+0.001, +0.075]; extra jobs alone +0.026 [−0.008, +0.068];
label fix alone +0.007 [−0.011, +0.029]. The extra data mainly improves precision (noise kept: 57 → 35).
The selected classifier cuts the noise reaching the matcher by 85% vs the parser and misses fewer requirements,
at no API cost and deterministically; it is 0.03 F1 below its fixed LLM teacher.

**Known limits.** The gold set is Claude-drafted and human-reviewed, not blind. Section headings that the parser does not
detect (e.g. "What You'll Gain") let footer lines inherit the previous heading. 5 extra jobs (40 lines) failed in the
preferred relabel (rate limit) and keep their original labels. Test has 36 jobs, so differences under ~0.03 F1 are noise.

## Run

From the repository root (Windows PowerShell or bash). LLM steps need Vertex AI and ADC; the pool file
`data/training_data/filtered_3802_jobs.json` comes from Jasper and is not committed (30 MB).

```sh
uv run --project src/line-classifier python src/line-classifier/export_lines.py
uv run --project src/line-classifier python src/line-classifier/export_extra_lines.py --n 300
uv run --project src/matcher python src/line-classifier/label_llm.py --model openai/gpt-oss-120b-maas
uv run --project src/matcher python src/line-classifier/label_llm.py --lines data/labels/lines/extra_lines.jsonl --model openai/gpt-oss-120b-maas
uv run --project src/matcher python src/line-classifier/relabel_preferred.py --model openai/gpt-oss-120b-maas
uv run --project src/line-classifier python src/line-classifier/train.py --C 4 --features text,heading,simple --extra 300 --cv
uv run --project src/line-classifier python src/line-classifier/evaluate.py --models out/line-classifier/tfidf-lr-basic-C4.0-extra300-pfix/predictions.jsonl
```

`train.py --no-fix` ignores the preferred-section fix; `--extra N` sets the learning-curve size; `--wandb` logs the run
to Weights & Biases. Outputs go to `out/line-classifier/` (git-ignored). Any new model should use the same splits and
`evaluate.py` so results stay comparable.

## Next

W&B tracking, an embedding + LR model and a fine-tuned transformer (Vertex AI) for comparison, integration into the
JD parser, and serving through the API on Cloud Run.
