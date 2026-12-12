# ML workflow: training the v5 line classifier (Vertex AI + MLflow)

```
bash scripts/setup.sh train
  -> Vertex pipeline careergraph-line-classifier-v5 (runs as careergraph-pipeline)
       prepare   check data/line-classifier/v5 (uploaded to TRAIN_DATA_URI), record file hashes and counts
       baseline  first run only: the Colab-trained production checkpoints become MLflow version 1, alias "production"
       train     3 seeds x 8 epochs, bge-small + 6 line features, one NVIDIA T4 (~35 min)
       evaluate  test metrics + gate against "production"; a failing gate stops the pipeline
       register  new MLflow model version, alias "candidate"
bash scripts/setup.sh mlflow-ui           compare runs, curves, versions
bash scripts/setup.sh promote VERSION     copy the version's checkpoints to MODELS_URI, alias "production",
                                          rebuild + redeploy the line-classifier-v5 service
```

## What is tracked in MLflow

Experiment and registered model are both `line-classifier-v5`.

| Per run | |
|---|---|
| params | base model, epochs, lr, batch, max_len, seeds, warmup, dropout, kept epoch per seed, SHA-256 of both data files, number of training lines |
| curves (step = epoch) | `seed{1,2,3}_loss`, `seed{n}_val_f1_{G,S,I}`, `seed{n}_val_middle` (val lines between the two online cut-offs) |
| test metrics | `test_f1_{G,S,I,any}` with precision, recall, 95% CI (JDs resampled), threshold chosen on val; per-seed F1; online bands (`band_drop_missed_any` = true lines below 0.01 that never reach the LLM) |
| tags | `kind` (baseline / train / smoke), `gate` (pass / fail), `source_commit`, `image`, `device` |
| artifacts | `model/` (the 3 checkpoints, loadable by `select_v5.load_models`), `evaluation/report.txt`, predictions, epoch history |

Storage is serverless: `MLFLOW_STORE/mlflow.db` (SQLite) plus `MLFLOW_STORE/artifacts/` in the bucket
(`src/line-classifier/tracking.py`). Each step downloads the database, logs, and uploads it only if no
other run uploaded meanwhile, so two concurrent trainings fail loudly instead of losing a run.
`mlflow-ui` opens a read-only copy in Cloud Shell (Web Preview, port 8080).

## The gate (`src/line-classifier/v5_eval.py`)

A trained model is registered only if, on the 36 test JDs, compared with the `production` version:

- any-class F1 is at most 0.02 lower (the seed-to-seed spread in the Colab run was 0.004; the CI is about ±0.02),
- each class F1 (G, S, I) is at most 0.03 lower,
- at most 5 more true lines fall below 0.01 (those are dropped before the LLM sees them).

Registering does not change what is served; `promote` does, and it keeps the replaced checkpoints
under `MODELS_URI/archive/`. Do not promote while the daily run is parsing (its parse step checks the
classifier model does not change mid-run). Parse results are cached by JD text, not by classifier
version, so promoting does not re-parse existing jobs; new and changed JDs use the new model.

## Same code as serving

Training imports `cg_v5.hd` (heading path) and `select_v5.simple_features` (6 line features) from
`src/jd-parser/`, the files the classifier service uses, and saves checkpoints with the keys
`select_v5.load_models` reads. CI trains one epoch of a tiny BERT on CPU and loads the result with
`select_v5.load_models` (job `training-smoke`).

The evaluation code reproduces the Colab `report_v5.txt` from the notebook's saved predictions: G, I
and any exactly; S F1 0.888 vs 0.885, because the saved scores were rounded to 4 decimals
(the new pipeline saves 6).

## Files

| File | What it is |
|---|---|
| `steps.py` | The step commands (prepare, baseline, train, evaluate, register, promote) |
| `Dockerfile`, `cloudbuild.yaml` | Training image: PyTorch 2.5.1 CUDA 12.1, transformers 4.46.3, MLflow 3.18.1, bge-small baked in |
| `test_steps.py` | Tests: data rules, report reproduction, gate, full MLflow flow on a local store, CPU smoke training |
| `../line_classifier_pipeline.py` | The Vertex pipeline (compile + submit) |
| `../../src/line-classifier/` | `v5_data.py`, `v5_train.py`, `v5_eval.py`, `tracking.py` |
| `../../data/line-classifier/v5/` | Lines and labels (539 JDs), plus the Colab predictions and report used for the baseline |

## Cost

One training run: about 35 minutes of training on an n1-standard-4 with one T4, plus Vertex start-up time for each step; expect about 50 minutes end to end.
`train smoke` (12 JDs, 1 epoch, never registered) checks the plumbing in roughly 15 minutes, mostly Vertex start-up time.
