# ML workflow: training and deploying the v5 line classifier (Vertex AI + MLflow)

```
trigger   push to main touching data/line-classifier/**, src/line-classifier/**, the training code or the
          inference code it shares  ->  .github/workflows/retrain.yml   (or by hand: bash scripts/setup.sh train)
            build the training image, then submit:
Vertex pipeline careergraph-line-classifier-v5 (runs as careergraph-pipeline)
  prepare   check data/line-classifier/v5 (uploaded to TRAIN_DATA_URI), record file hashes and counts
  baseline  first run only: the Colab-trained production checkpoints become MLflow version 1, alias "production"
  train     3 seeds x 8 epochs, bge-small + 6 line features, one NVIDIA T4 (~35 min)
  evaluate  test metrics + gate against "production" (quality and LLM cost); a failing gate stops the pipeline
  register  new MLflow model version, alias "candidate"
  deploy    wait while the daily run is parsing; copy the checkpoints to MODELS_URI/serving/mlflow-v<N>/;
            new Cloud Run revision of line-classifier-v5 with MODEL_URI pointing there; check /metadata returns
            the fingerprint of exactly those checkpoints, else route traffic back to the previous revision;
            alias "production"
bash scripts/setup.sh mlflow-ui           compare runs, curves, versions
bash scripts/setup.sh promote VERSION     the same deploy by hand, for any version (e.g. back to version 1)
```

Rollback without retraining: `bash scripts/setup.sh promote <older version>`, or move traffic in Cloud Run
(`gcloud run services update-traffic line-classifier-v5 --to-revisions <revision>=100`); every revision
keeps the model folder it was deployed with.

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

A trained model is registered and deployed only if, on the 36 test JDs, compared with the `production` version:

| Check | Threshold | Why |
|---|---|---|
| any-class F1 | at most 0.02 lower | the seed-to-seed spread in the Colab run was 0.004; the 95% CI is about ±0.02 |
| each class F1 (G, S, I) | at most 0.03 lower | per-class CIs are wider (G and I have ~90 positives each) |
| true lines scored below 0.01 | at most 5 more | those are dropped before the LLM ever sees them |
| lines between 0.01 and 0.9 | at most 10% more | each one costs an LLM judgment in the daily parse |

First Vertex run (2026-12-12): any F1 0.903 (production 0.903), G 0.936, S 0.891, I 0.907, 6 true lines
dropped (production 7), but 304 lines for the LLM vs 256 (+19%). It was registered as version 2 before the
cost check existed; with the cost check it would not be deployed, and it was not.

Deploying waits while the daily pipeline runs, because its parse step pins the classifier model for the
whole run. Parse results are cached by JD text, not by classifier version, so a new model does not
re-parse existing jobs; new and changed JDs use it.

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
| `steps.py` | The step commands (prepare, baseline, train, evaluate, register, deploy, promote) |
| `../../src/line-classifier/deploy.py` | Cloud Run deploy: wait for the daily run, new revision, `/metadata` check, rollback |
| `../../.github/workflows/retrain.yml` | The trigger: new data or code on main -> image build -> pipeline |
| `Dockerfile`, `cloudbuild.yaml` | Training image: PyTorch 2.5.1 CUDA 12.1, transformers 4.46.3, MLflow 3.18.1, bge-small baked in |
| `test_steps.py` | Tests: data rules, report reproduction, gate, full MLflow flow on a local store, deploy/rollback against a fake Cloud Run, CPU smoke training |
| `../line_classifier_pipeline.py` | The Vertex pipeline (compile + submit) |
| `../../src/line-classifier/` | `v5_data.py`, `v5_train.py`, `v5_eval.py`, `tracking.py`, `deploy.py` |
| `../../data/line-classifier/v5/` | Lines and labels (539 JDs), plus the Colab predictions and report used for the baseline |

## Setting up the trigger (once)

```bash
bash scripts/setup.sh github-trigger OWNER/REPO     # service account careergraph-retrainer + Workload Identity
```

Then add the four repository variables it prints (GitHub > Settings > Secrets and variables > Actions >
Variables; needs repository admin). Only the main branch of that repository can use the account, and it can
only push the training image, use the bucket and submit Vertex runs as careergraph-pipeline.

## Cost

One training run: about 35 minutes of training on an n1-standard-4 with one T4, plus Vertex start-up time for each step; expect about 50 minutes end to end.
`train smoke` (12 JDs, 1 epoch, never registered) checks the plumbing in roughly 15 minutes, mostly Vertex start-up time.
