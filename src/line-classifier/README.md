# Line classifier v5 (training)

Model: `BAAI/bge-small-en-v1.5` fine-tuned on (heading path, line) pairs plus 6 line features
(is_heading, had_bullet, ends_with_colon, has_digit, log1p(words), short), CLS embedding +
features -> linear layer -> sigmoid over G / S / I. Three seeds; scores are averaged.

| | G | S | I | any |
|---|---|---|---|---|
| test F1 (36 JDs) | 0.947 | 0.885 | 0.902 | 0.903 |

Data: 539 JDs (`lines_539_v2.jsonl.gz`, lines from `cg_v5.prepare`), labelled with the v5 guide
(`src/jd-parser/prompts/guide_v5.txt`) in `labels3_v5.jsonl`; split by employer.
Checkpoints: `model3label_v5_s{1,2,3}.pt` in `gs://<bucket>/careergraph/ml/line-classifier/v5/`.
Training ran in Colab (T4); the notebook is in Drive `CareerGraph Practice/retrain/`.
Serving: `cloud/line_classifier_serve/` (inference code is `src/jd-parser/select_v5.py`).

The MS3 binary classifier and its scripts were removed; see `docs/history/`.
