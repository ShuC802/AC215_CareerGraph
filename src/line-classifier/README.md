# Line classifier v5 (training)

Model: `BAAI/bge-small-en-v1.5` fine-tuned on (heading path, line) pairs plus 6 line features
(is_heading, had_bullet, ends_with_colon, has_digit, log1p(words), short), CLS embedding +
features -> linear layer -> sigmoid over G / S / I. Three seeds; scores are averaged.

| | G | S | I | any |
|---|---|---|---|---|
| test F1 (36 JDs), production model | 0.947 | 0.885 | 0.902 | 0.903 |

Data: 539 JDs (`data/line-classifier/v5/lines_539_v2.jsonl.gz`, lines from `cg_v5.prepare`), labelled
with the v5 guide (`src/jd-parser/prompts/guide_v5.txt`) in `labels3_v5.jsonl.gz`; split by employer
(468 / 35 / 36 JDs). Labelling used gpt-oss-120b in Colab and is not part of the pipeline: labels are
a versioned dataset, and their SHA-256 is recorded on every training run.

| File | What it is |
|---|---|
| `v5_data.py` | Load and check the data (every line labelled, each JD in one split), manifest with hashes |
| `v5_train.py` | Training (the Colab notebook `Retrain_3_Labels.ipynb` cell 4 as a function) |
| `v5_eval.py` | Test metrics as in the notebook, plus the gate against the production model |
| `tracking.py` | MLflow on a SQLite file in GCS; model registry helpers |
| `deploy.py` | Serve a registered version on Cloud Run: new revision, `/metadata` check, rollback |

Pipeline, MLflow, gate and promotion: [cloud/line_classifier_train/README.md](../../cloud/line_classifier_train/README.md).
Serving: `cloud/line_classifier_serve/` (inference code is `src/jd-parser/select_v5.py`).
