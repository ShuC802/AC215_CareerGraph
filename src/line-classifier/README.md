# Line classifier (MS3)

**Task:** for each line of a job description, decide whether it should be checked against a resume (1) or not (0).
The rule JD parser passes many non-requirements to the matcher (45% of the lines it keeps on our test set: headings,
benefits, legal text, values, soft skills). The classifier is intended to filter lines before parsing and matching;
the deployed API has not yet been connected to the JD parsing pipeline.
`keep = true` means "a concrete requirement that resume evidence can confirm", not "anything that is not boilerplate":
duties ("you'll build dashboards") and soft skills ("communicate clearly", "attention to detail") are dropped on purpose,
even under a "Minimum requirements" heading, because the matcher cannot verify them and they create false gaps.

## Original experiment results (held-out test set)

36 jobs, 1,441 lines, 331 positive. Gold labels drafted by Claude and reviewed line by line by a team member.
95% intervals by resampling jobs.

| System | Precision | Recall | F1 [95% CI] | Non-requirements kept | Requirements missed | Avg precision |
|---|---|---|---|---|---|---|
| Rule parser (baseline) | 0.545 | 0.843 | 0.662 [0.614, 0.717] | 233 | 52 | – |
| LLM labels (teacher, with preferred fix) | 0.929 | 0.949 | 0.939 [0.918, 0.959] | 24 | 17 | – |
| Model 1: TF-IDF + LR | 0.897 | 0.918 | 0.907 [0.888, 0.929] | 35 | 27 | 0.948 |
| Model 2: frozen embeddings + MLP | 0.899 | 0.915 | 0.907 [0.883, 0.931] | 34 | 28 | 0.963 |
| **Model 3: fine-tuned transformer** (seed 1) | **0.941** | **0.921** | **0.931 [0.910, 0.953]** | **19** | **26** | **0.968** |
| Model 3, seeds 1-3 | 0.941-0.953 | 0.912-0.921 | 0.931-0.933 | 15-19 | 26-29 | 0.957-0.975 |

Paired differences in F1 (95% CI): model 3 − model 1 +0.024 [+0.002, +0.047]; model 3 − model 2 +0.024 [+0.009, +0.040];
model 1 − baseline +0.245 [+0.195, +0.294]. Model 3 keeps 92% fewer non-requirements than the parser, misses fewer
requirements, and is within 0.01 F1 of its LLM teacher with no API calls.
The deployed model is the Vertex AI five-epoch run of model 3 (same code, data and seed 1); on the held-out set it
scores the same as the seed-1 row above (precision 0.941, recall 0.921, F1 0.931).

The table preserves the original experiment. Later W&B reruns are separate
records: Model 1 with C=4 reached test F1 0.9048; Model 2's new CV search
selected alpha=0.1 and reached 0.8919; a separate fixed alpha=1 reproduction
reached 0.9096. The alpha=1 score was not the result of the new parameter
search. Do not choose between these runs by comparing their held-out test scores.

## Data and labels (`data/labels/lines/`)

| Step | Script | Output |
|---|---|---|
| Split the 239 snapshot JDs into lines; split by job into train / val / test | `export_lines.py` | `lines.jsonl` (9,088 lines) |
| Labeling rule (binary, lenient) | `LABELING_GUIDE.md` | guide `line-guide-v2` |
| Human-reviewed test gold | – | `test_draft.csv` (`label_human`) |
| 300 extra training jobs from the 3,802-job pool: HTML stripped, de-duplicated, overlap with the snapshot removed | `export_extra_lines.py` | `extra_lines.jsonl` (11,833 lines) |
| LLM labels (gpt-oss-120b on Vertex AI) for every line | `label_llm.py` | `labels_llm.jsonl` |
| Fix: re-ask lines under "preferred / bonus" headings (raised teacher test F1 0.903 → 0.939) | `relabel_preferred.py` | `labels_llm_fix.jsonl` |

Rule: 1 = concrete requirements (tools, methods, education, years, experience types, named languages, tech stacks),
required or preferred, and strictly worded eligibility (enrollment, graduation, location, work authorization, start date).
0 = headings, company text, benefits, legal, duties, soft skills, attitudes, vague conditions.

## Models

Shared protocol: same training data (train split + 300 extra jobs = 18,076 lines, LLM labels with the fix); same inputs
(the line, its section heading, six simple features); hyperparameters chosen on train or val only; the threshold
chosen on val by one function (`train.pick_threshold`: best precision with val recall ≥ 0.85); test used once.

| # | Script | Representation | Classifier | Selection (grouped 5-fold CV F1) |
|---|---|---|---|---|
| 1 | `train.py` | TF-IDF of line (word + char n-grams) and heading | logistic regression, C = 4 | CV 0.886 ± 0.017 |
| 2 | `train_embed.py` | frozen `BAAI/bge-small-en-v1.5` embeddings of line and heading | MLP (256), alpha = 1 | CV 0.873 ± 0.019 |
| 3 | `train_transformer.py` | `bge-small` fine-tuned on "heading [SEP] line" | [CLS] + simple features → linear | CV 0.918 ± 0.013 |

Findings:
- More data: val F1 rises from 0 to 100 extra jobs (+0.02), then flattens.
- Model 2: a linear model on frozen embeddings underfits (CV 0.795); embeddings capture topic, but the label depends on
  role ("you will build X" vs "experience with X"). An MLP closes most of the gap.
- Model 3: lr 3e-5, batch 32, up to 5 epochs, best epoch by val (3-4 in every run); 3 seeds within 0.002 test F1;
  CPU and GPU runs agree on 99% of val decisions.

## Run (from the repository root)

```sh
# model 1 and 2
uv run --project src/line-classifier python src/line-classifier/train.py --C 4 --features text,heading,simple --extra 300 --cv
uv run --project src/line-classifier --extra nn python src/line-classifier/train_embed.py --extra 300 --sweep --input separate --head mlp --grid 0.1,0.3,1,3
# model 3 (GPU picked up automatically; about 6 min on a T4, 2 h on a laptop CPU)
uv run --project src/line-classifier --extra nn python src/line-classifier/train_transformer.py --extra 300 --epochs 5 --seed 1
uv run --project src/line-classifier --extra nn python src/line-classifier/train_transformer.py --extra 300 --epochs 5 --seed 1 --cv
# test evaluation (once)
uv run --project src/line-classifier python src/line-classifier/evaluate.py --models <model folder>/predictions.jsonl ...
```

Free GPU: `python src/line-classifier/make_colab_bundle.py`, open `colab_finetune.ipynb` in Colab (T4), upload
`out/colab/line_classifier_bundle.zip`, run all cells. LLM labeling (`label_llm.py`, `relabel_preferred.py`) needs
Vertex AI credentials; all labels are already committed. All scripts accept `--wandb`.

## Serving

```python
from classify import LineClassifier                 # src/line-classifier on sys.path
clf = LineClassifier("<model folder>")
kept = [l["text"] for l in clf.classify(job["description_text"]) if l["keep"]]   # each line: score, keep, heading
```

`classify.py` splits lines with the same rules as the training export (checked: identical scores to training).
For model 3, run `export_finetuned.py <model folder>` once; the folder (`encoder/` + `head.pt`, about 130 MB) then loads
offline. Model 3 needs torch + transformers (`--extra nn`); model 1 needs only scikit-learn (light fallback).
Model folders live in `out/line-classifier/` and are not in git.

The deployed model folder is the exported Vertex run in GCS (path in the
[serving guide](../../cloud/line_classifier_serve/README.md)); the `ms3-model` Cloud Run service wraps `classify.py`.

## Known limits

36 test jobs, so differences under ~0.02 F1 are noise. Headings the parser does not detect let footer lines inherit the previous heading. 5 extra jobs (40 lines) kept their original labels after the preferred fix (rate limit).

## Current deployment and next integration

Model 3 completed its five-epoch Vertex AI training run, was logged to W&B,
and is served by the `ms3-model` Cloud Run API. See the
[training guide](../../cloud/line_classifier_train/README.md) and
[serving guide](../../cloud/line_classifier_serve/README.md). The preprocessing
pipeline produces a JD parse queue, but the classifier and JD parser are not
connected to that queue yet.
