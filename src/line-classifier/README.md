# Line classifier (MS3)

**Question:** is this line of a job description worth checking against a resume? (1 = yes, 0 = no)

The rule JD parser passes many lines to the matcher that should not be compared with a resume (headings,
benefits, legal text, company values, soft skills). On our human-reviewed test set, about **45% of the lines
the parser keeps are not requirements** under our lenient rule. This classifier filters them out before matching.

## Data and labels

| Step | Script | Output |
|---|---|---|
| 1. Split all 239 JDs into lines, record what the rule parser did (baseline), split by job (train / val / test) | `export_lines.py` | `data/labels/lines/lines.jsonl` (9,088 lines) |
| 2. Label rules (phase 1: binary, lenient) | `LABELING_GUIDE.md` | `line-guide-v2` |
| 3. LLM labels for every line (gpt-oss-120b on Vertex, one call per job, cached) | `label_llm.py` | `data/labels/lines/labels_llm.jsonl` |
| 4. Test set: 36 jobs, 1,441 lines, **drafted by Claude and reviewed line by line by a team member** | `make_label_sheet.py` (blind sheets, optional) | `data/labels/lines/test_draft_claude.csv` (`label_human` = gold) |

**Label rule (summary):** 1 = technical requirements (tools, methods, education, GPA, years, concrete experience types,
named spoken languages, tech-stack lists) and explicitly worded eligibility (enrollment, graduation window, location /
on-site days, work authorization, start date, duration, full-time). 0 = headings, company text, benefits, pay, legal,
duties, fragments, soft skills, attitudes, and vague conditions. When in doubt, 0.

Splits are by job (a posting's lines never appear in two splits), stratified by role family. The test set is never
used for training or model selection.

## Model

TF-IDF (word 1-2 grams + character 3-5 grams) of the line, TF-IDF of its section heading, and a few simple features
(is a heading, bullet, ends with a colon, has digits, length, fragment), fed to logistic regression with balanced
class weights. No API calls at inference. Optional feature groups (`--features`) for ablations: `context`
(section kind, position, distance from the heading), `cues` (the parser's own regex signals), `parser` (the parser's decision).

- Trained on LLM labels (train split, 6,243 lines); C chosen by 5-fold cross-validation grouped by job.
- Threshold chosen on val: best precision with val recall >= 0.85.

## Results (phase 1, 2026-11)

Ablation, grouped 5-fold CV on train (C = 4): all feature sets are within noise, so we keep the simplest.

| Features | CV F1 (mean ± std) |
|---|---|
| **text + heading + simple (selected)** | **0.872 ± 0.021** |
| + context | 0.870 ± 0.028 |
| + context + cues | 0.877 ± 0.028 |
| + context + cues + parser decision | 0.874 ± 0.029 |

Held-out test set (1,441 lines, 36 jobs, 331 positive; 95% intervals by resampling jobs):

| System | Precision | Recall | F1 [95% CI] | Lines kept that are not requirements | Requirements missed |
|---|---|---|---|---|---|
| Rule parser (baseline) | 0.545 | 0.843 | 0.662 [0.614, 0.717] | 233 | 52 |
| LLM labels (teacher) | 0.919 | 0.888 | 0.903 [0.870, 0.944] | 26 | 37 |
| **Classifier (selected)** | **0.841** | **0.909** | **0.874 [0.841, 0.913]** | **57** | **30** |

F1 gain of the classifier over the baseline: +0.21 (95% CI +0.18 to +0.24). Noise reaching the matcher drops by 76%
and fewer requirements are missed. The classifier gets close to its LLM teacher with no API cost, in milliseconds,
deterministically.

Known limits: footer text under an empty heading (e.g. Merck's "Preferred Skills:" before the legal footer) is still kept;
explicit eligibility lines are rare and sometimes missed; the gold set is Claude-drafted and human-reviewed, not blind.

## Run

From the repository root (Windows PowerShell or bash):

```sh
uv run --project src/line-classifier python src/line-classifier/export_lines.py
uv run --project src/matcher python src/line-classifier/label_llm.py --model openai/gpt-oss-120b-maas   # needs Vertex + ADC
uv run --project src/line-classifier python src/line-classifier/train.py --C 4 --cv --features text,heading,simple --name ablation-basic
uv run --project src/line-classifier python src/line-classifier/evaluate.py --models out/line-classifier/ablation-basic/predictions.jsonl
```

Add `--wandb` to `train.py` to log a run to Weights & Biases (after `wandb login`). Outputs go to `out/line-classifier/` (git-ignored).

## Next

W&B tracking, a fine-tuned transformer trained on Vertex AI for comparison, integration into the JD parser,
and serving through the API on Cloud Run.
