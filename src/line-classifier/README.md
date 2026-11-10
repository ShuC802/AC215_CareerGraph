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

## Models

All models share one protocol, so results are directly comparable: the same training data (LLM labels, train split +
300 extra jobs = 18,076 lines, with the preferred-section fix), the same three inputs (the line, its section heading,
six simple features: heading, bullet, ends with a colon, digits, length, fragment), hyperparameters chosen by the same
grouped 5-fold CV on train (model 3: by val, see below), the decision threshold chosen on val by one shared function
(`train.pick_threshold`: best precision with val recall >= 0.85, grid 0.05-0.995), and one evaluation on test.
No API calls at inference.

| # | Model | Script | Text representation | Classifier | Selected setting |
|---|---|---|---|---|---|
| 1 | TF-IDF + LR | `train.py` | TF-IDF word 1-2 grams + char 3-5 grams (line), TF-IDF (heading) | logistic regression, balanced | C = 4, threshold 0.61 |
| 2 | Embedding + MLP | `train_embed.py` | frozen `BAAI/bge-small-en-v1.5` (local, 384 dims), line and heading encoded separately | one hidden layer (256), positives repeated to balance | alpha = 1.0, threshold 0.73 |
| 3 | Fine-tuned transformer | `train_transformer.py` | `BAAI/bge-small-en-v1.5` fine-tuned end to end; input "[CLS] heading [SEP] line [SEP]" | [CLS] vector + six simple features → linear layer, positive loss weight | 5 epochs (best by val), threshold 0.98 (seed 1) |

## Results

**Feature ablation** (grouped 5-fold CV on train, C = 4): all within noise, so we keep the simplest set.

| Features | CV F1 (mean ± std) |
|---|---|
| **text + heading + simple (selected)** | **0.872 ± 0.021** |
| + context (section kind, position) | 0.870 ± 0.028 |
| + context + parser's regex cues | 0.877 ± 0.028 |
| + context + cues + parser decision | 0.874 ± 0.029 |

**Model 2 variants** (grouped 5-fold CV F1 on train, best value of each grid). A linear model on frozen embeddings
underfits (train-set F1 0.84 vs 0.97 for TF-IDF): the embeddings encode what a line is about, while the label depends on
the role it plays (a duty and a requirement can share the same topic). A small non-linear head fixes most of the gap.

| Input | Classifier | CV F1 |
|---|---|---|
| line and heading encoded separately | LR (C 0.001-1) | 0.795 ± 0.018 |
| one sentence "heading: line" | LR | 0.773 ± 0.020 |
| **line and heading encoded separately** | **MLP (alpha 0.001-3)** | **0.873 ± 0.019** |
| one sentence "heading: line" | MLP | 0.870 ± 0.018 |

CV is flat for alpha 0.001-1 (0.869-0.873) and drops at 3 (0.849). For reference, model 1: 0.886 ± 0.017.

**Model 3** (seed 1; AdamW lr 3e-5, batch 32, max 128 tokens, warm-up 10% then linear decay, weight decay 0.01,
dropout 0.1; standard settings, not swept: one CPU run takes 1-2 hours). Val F1 at threshold 0.5 after each epoch:

| Run | Epoch 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| `--epochs 3` | 0.876 | 0.894 | 0.908 | | |
| `--epochs 5` (selected) | 0.855 | 0.880 | 0.905 | 0.904 | **0.910** |

Val F1 levels off after epoch 3; more epochs are unlikely to help much. Selected run on val, at its threshold 0.98:
precision 0.920, recall 0.890, F1 0.904 (model 1: 0.895, model 2: 0.896). Fine-tuned scores pile up near 0 and 1
(76% of val lines < 0.05, 21% > 0.95), which is why the threshold grid now extends to 0.995 (models 1 and 2 keep
their thresholds 0.61 and 0.73; checked with `set_threshold.py`). **Still to do before test:** seeds 2 and 3 with the
same settings, and grouped 5-fold CV at 5 epochs (GPU recommended); then one test evaluation of all three seeds,
reporting F1 and the threshold-free average precision for models 1-3.

**Learning curve** (val F1, cleaned extra data, before the preferred fix): 0 extra jobs 0.852, 100 → 0.873,
200 → 0.876, 300 → 0.877. Gains flatten after ~100 jobs: more of the same data helps little; the next step is a
stronger model, not more labels.

**Held-out test set** (1,441 lines, 36 jobs, 331 positive; 95% intervals by resampling jobs):

| System | Precision | Recall | F1 [95% CI] | Kept, not a requirement | Requirements missed |
|---|---|---|---|---|---|
| Rule parser (baseline) | 0.545 | 0.843 | 0.662 [0.614, 0.717] | 233 | 52 |
| LLM labels (teacher) | 0.919 | 0.888 | 0.903 [0.870, 0.944] | 26 | 37 |
| LLM labels + preferred fix | 0.929 | 0.949 | 0.939 [0.918, 0.959] | 24 | 17 |
| Model 1, snapshot train only | 0.841 | 0.909 | 0.874 [0.841, 0.913] | 57 | 30 |
| Model 1, + preferred fix | 0.847 | 0.918 | 0.881 [0.849, 0.923] | 55 | 27 |
| **Model 1: TF-IDF + LR, + fix + 300 extra jobs** | **0.897** | **0.918** | **0.907 [0.888, 0.929]** | **35** | **27** |
| **Model 2: embedding + MLP, same data** | **0.899** | **0.915** | **0.907 [0.883, 0.931]** | **34** | **28** |

Paired job-level bootstrap (F1 difference, 95% CI): model 1 (final) vs baseline +0.245 [+0.195, +0.294];
model 1 final vs snapshot-only +0.034 [+0.001, +0.075]; extra jobs alone +0.026 [−0.008, +0.068];
label fix alone +0.007 [−0.011, +0.029]; model 2 − model 1 −0.000 [−0.019, +0.018]. The extra data mainly improves
precision (noise kept: 57 → 35). Both models cut the noise reaching the matcher by 85% vs the parser and miss fewer
requirements, at no API cost and deterministically; both are 0.03 F1 below the fixed LLM teacher. Models 1 and 2 tie
but make different mistakes (they disagree on 48 test lines, each right on 24), so an ensemble chosen on val is a
possible follow-up (noted after seeing test, so it would need a fresh evaluation).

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
uv run --project src/line-classifier --extra nn python src/line-classifier/train_embed.py --extra 300 --sweep --input separate --head mlp --grid 0.1,0.3,1,3
uv run --project src/line-classifier python src/line-classifier/evaluate.py --models out/line-classifier/tfidf-lr-basic-C4.0-extra300-pfix/predictions.jsonl out/line-classifier/embed-mlp-separate-bge-small-en-v1.5-a1.0-extra300-pfix/predictions.jsonl
```

The `nn` extra installs sentence-transformers and torch (CPU is enough); embeddings are cached in
`out/line-classifier/_embeddings/`.

Model 3 (fine-tuning; on CPU use `--threads` = number of performance cores, on a GPU it is picked up automatically):

```sh
uv run --project src/line-classifier --extra nn python src/line-classifier/train_transformer.py --extra 300 --limit 300 --epochs 1   # smoke test, minutes
uv run --project src/line-classifier --extra nn python src/line-classifier/train_transformer.py --extra 300 --epochs 5 --seed 1     # also --seed 2, --seed 3
uv run --project src/line-classifier --extra nn python src/line-classifier/train_transformer.py --extra 300 --epochs 5 --seed 1 --cv
```

Test evaluation, run once after all model 3 seeds exist:

```sh
uv run --project src/line-classifier python src/line-classifier/evaluate.py --models out/line-classifier/tfidf-lr-basic-C4.0-extra300-pfix/predictions.jsonl out/line-classifier/embed-mlp-separate-bge-small-en-v1.5-a1.0-extra300-pfix/predictions.jsonl "out/line-classifier/finetune-bge-small-en-v1.5-lr3e-05-e5-s*-extra300-pfix/predictions.jsonl"
```

**Using a trained model** (pipeline / API): `classify.py` splits a JD into lines with the same rules as the export and
returns a score and keep decision per line, for any of the three model folders (checked: identical scores to the
training run's predictions on val jobs).

```python
from classify import LineClassifier            # src/line-classifier on sys.path
clf = LineClassifier("out/line-classifier/<model folder>")
kept = [l["text"] for l in clf.classify(job["description_text"]) if l["keep"]]
```

`set_threshold.py <model folder>` re-picks a threshold from saved val scores without retraining.
Model files are not in git (`out/` is ignored; model 3 is about 130 MB): retrain with the commands above, or copy the folder.

`train.py --no-fix` ignores the preferred-section fix; `--extra N` sets the learning-curve size; `--wandb` logs the run
to Weights & Biases. Outputs go to `out/line-classifier/` (git-ignored). Any new model should use the same splits and
`evaluate.py` so results stay comparable.

## Next

Model 3 seeds 2-3 and CV, then the single test evaluation. Training pipeline, W&B tracking, Vertex AI and serving are
owned by the pipeline workstream; every model here is a CLI script with the same output files (`--wandb` optional), and
`classify.py` is the inference entry point.
