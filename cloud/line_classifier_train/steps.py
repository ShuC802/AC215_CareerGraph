"""Steps of the v5 line-classifier training pipeline (one container command each).

    prepare   check the labelled data, copy it with a manifest of file hashes and counts
    baseline  once: record the Colab-trained production model in MLflow as version 1 ("production")
    train     train 3 seeds (GPU), log params, per-epoch curves and checkpoints to an MLflow run
    evaluate  test-set metrics + gate (quality and LLM cost) against the production version
    register  the gated run becomes a new registered version with alias "candidate"
    deploy    the registered version goes live on the classifier service (src/line-classifier/deploy.py),
              is verified through /metadata, and gets alias "production"; failure rolls traffic back
    promote   the same deploy for any version, by hand from Cloud Shell (e.g. to go back to version 1)

Each step that touches MLflow opens tracking.session(store) only for the time it logs, so the
35-minute training does not hold the tracking database. See cloud/line_classifier_train/README.md.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "line-classifier"))

import tracking  # noqa: E402
import v5_data  # noqa: E402

COLAB_PREDICTIONS = "colab_predictions_v5.jsonl.gz"
COLAB_REPORT = "colab_report_v5.txt"
CHECKPOINTS = tuple(f"model3label_v5_s{s}.pt" for s in (1, 2, 3))
SMOKE = dict(jobs={"train": 6, "val": 3, "test": 3}, epochs=1, seeds=(1,), batch=8)


def fetch(uri: str) -> Path:
    """A local folder with the files under uri (gs:// is downloaded to a temp folder)."""
    if not uri.startswith("gs://"):
        return Path(uri)
    dest = Path(tempfile.mkdtemp(prefix="data-"))
    tracking.download_dir(uri, dest)
    return dest


def write_jsonl_gz(path: Path, rows) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def subset(rows: list[dict], jobs_per_split: dict[str, int]) -> list[dict]:
    """The first n JDs of each split (smoke runs)."""
    keep = set()
    for s, n in jobs_per_split.items():
        seen = []
        for r in rows:
            if r["split"] == s and r["job_id"] not in seen:
                seen.append(r["job_id"])
        keep.update(seen[:n])
    return [r for r in rows if r["job_id"] in keep]


def _tags(kind: str) -> dict:
    return {"kind": kind, "source_commit": os.environ.get("SOURCE_COMMIT", "unknown"),
            "image": os.environ.get("TRAIN_IMAGE", "unknown")}


# ------------------------------------------------------------------ prepare
def prepare(data: str, out: Path) -> dict:
    manifest = v5_data.prepare(fetch(data), out)
    print(json.dumps(manifest, indent=2))
    return manifest


# ------------------------------------------------------------------ baseline
COLAB_EPOCH = re.compile(r"种子 (\d+) 第 (\d+) 轮 loss ([\d.]+)\s+门槛 ([\d.]+)\s+能力 ([\d.]+)\s+岗位信息 ([\d.]+)\s+中间段 (\d+)")
COLAB_PICK = re.compile(r"种子 (\d+) 用第 (\d+) 轮")


def colab_history(report: str) -> tuple[list[dict], dict[int, int]]:
    """Per-epoch val curves and the kept epoch per seed, read from the Colab report_v5.txt."""
    hist = [dict(seed=int(s), epoch=int(e), loss=float(lo), val_f1=dict(G=float(g), S=float(sk), I=float(i)), middle=int(m))
            for s, e, lo, g, sk, i, m in COLAB_EPOCH.findall(report)]
    return hist, {int(s): int(e) for s, e in COLAB_PICK.findall(report)}


def log_history(mlflow, history: list[dict]) -> None:
    for h in history:
        p = f"seed{h['seed']}_"
        mlflow.log_metrics({p + "loss": h["loss"], p + "val_middle": h["middle"],
                            **{p + f"val_f1_{k}": v for k, v in h["val_f1"].items()}}, step=h["epoch"])


def baseline(store: str, data: str, models_uri: str) -> str | None:
    """Register the Colab-trained production checkpoints as version 1, once. Returns the version."""
    import mlflow

    import v5_eval
    from v5_train import DEFAULTS

    with tracking.session(store) as exp_id:
        current = tracking.version_by_alias(tracking.PRODUCTION)
        if current is not None:
            print(f"production is already version {current.version}; nothing to do")
            return None
        local = fetch(data)
        rows, label = v5_data.load(local)
        with gzip.open(local / COLAB_PREDICTIONS, "rt", encoding="utf-8") as f:
            preds = [json.loads(line) for line in f]
        metrics, report = v5_eval.evaluate(rows, label, preds)
        colab_report = (local / COLAB_REPORT).read_text(encoding="utf-8")
        history, picked = colab_history(colab_report)
        ckpt = Path(tempfile.mkdtemp(prefix="prod-"))
        missing = [n for n in CHECKPOINTS if not tracking.download_file(f"{models_uri.rstrip('/')}/{n}", ckpt / n)]
        if missing:
            raise SystemExit(f"{models_uri} lacks {missing}")
        with mlflow.start_run(experiment_id=exp_id, run_name="v5-colab-production",
                              tags={**_tags("baseline"), "trained_in": "Colab T4, notebook Retrain_3_Labels.ipynb (2026-12-09)",
                                    "note": "test metrics recomputed from the notebook's saved predictions (rounded to 4 decimals)"}) as run:
            mlflow.log_params({**{k: v for k, v in DEFAULTS.items() if k != "seeds"}, "seeds": "1,2,3",
                               **{f"kept_epoch_seed{s}": e for s, e in picked.items()},
                               **{f"data_sha256_{n}": v5_data.sha256(local / n) for n in v5_data.DATA_FILES}})
            log_history(mlflow, history)
            mlflow.log_metrics(metrics)
            mlflow.log_text(report, "evaluation/report.txt")
            mlflow.log_text(colab_report, "evaluation/colab_report_v5.txt")
            mlflow.log_artifact(str(local / COLAB_PREDICTIONS), "evaluation")
            for name in CHECKPOINTS:
                mlflow.log_artifact(str(ckpt / name), "model")
            mlflow.set_tag("gate", "baseline")
        version = tracking.register(run.info.run_id, tracking.PRODUCTION,
                                    description="Colab-trained v5 checkpoints served by line-classifier-v5 since 2026-12-11")
        print(f"registered the production model as version {version.version} (run {run.info.run_id})")
        return str(version.version)


# ------------------------------------------------------------------ train
def train(store: str, prepared: Path, out: Path, smoke: bool = False, **overrides) -> str:
    import mlflow

    import v5_train

    manifest = v5_data.verify(prepared)
    rows, label = v5_data.load(prepared)
    if smoke:
        rows = subset(rows, SMOKE["jobs"])
        overrides = {"epochs": SMOKE["epochs"], "seeds": SMOKE["seeds"], "batch": SMOKE["batch"], **overrides}
    started = time.time()
    result = v5_train.train(rows, label, out / "model", **overrides)
    seconds = time.time() - started
    write_jsonl_gz(out / "predictions.jsonl.gz", result["preds"])
    (out / "history.json").write_text(json.dumps(result["history"], indent=2), encoding="utf-8")
    name = ("smoke-" if smoke else "train-") + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M")
    with tracking.session(store) as exp_id:
        with mlflow.start_run(experiment_id=exp_id, run_name=name,
                              tags={**_tags("smoke" if smoke else "train"), "device": result["device"]}) as run:
            cfg = result["config"]
            mlflow.log_params({**{k: v for k, v in cfg.items() if k != "seeds"}, "seeds": ",".join(map(str, cfg["seeds"])),
                               **{f"kept_epoch_seed{s}": e for s, e in result["picked"].items()},
                               **{f"data_sha256_{n}": h for n, h in manifest["data_sha256"].items()},
                               "train_lines": sum(r["split"] == "train" for r in rows)})
            log_history(mlflow, result["history"])
            mlflow.log_metric("train_minutes", seconds / 60)
            mlflow.log_artifacts(str(out / "model"), "model")
            mlflow.log_artifact(str(out / "predictions.jsonl.gz"), "evaluation")
            mlflow.log_artifact(str(out / "history.json"), "evaluation")
            run_id = run.info.run_id
    (out / "run.json").write_text(json.dumps({"run_id": run_id, "smoke": smoke}), encoding="utf-8")
    print(f"MLflow run {run_id} ({name}), {seconds / 60:.1f} minutes")
    return run_id


# ------------------------------------------------------------------ evaluate
def evaluate(store: str, prepared: Path, model: Path, out: Path) -> bool:
    import mlflow

    import v5_eval

    v5_data.verify(prepared)
    run = json.loads((model / "run.json").read_text(encoding="utf-8"))
    rows, label = v5_data.load(prepared)
    with gzip.open(model / "predictions.jsonl.gz", "rt", encoding="utf-8") as f:
        preds = [json.loads(line) for line in f]
    if run["smoke"]:
        ids = {p["line_id"] for p in preds}
        rows = [r for r in rows if r["split"] == "train" or r["line_id"] in ids]
    metrics, report = v5_eval.evaluate(rows, label, preds)
    with tracking.session(store):
        prod = tracking.version_by_alias(tracking.PRODUCTION)
        passed, checks = v5_eval.gate(metrics, tracking.metrics_of(prod))
        header = f"gate vs production version {prod.version if prod else '-'}: {'PASS' if passed else 'FAIL'}"
        text = "\n".join([header, *("  " + c for c in checks), "", report])
        with mlflow.start_run(run_id=run["run_id"]):
            mlflow.log_metrics({**metrics, "gate_passed": float(passed)})
            mlflow.log_text(text, "evaluation/report.txt")
            mlflow.set_tag("gate", "pass" if passed else "fail")
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.txt").write_text(text, encoding="utf-8")
    (out / "gate.json").write_text(json.dumps({"passed": passed, "checks": checks, "smoke": run["smoke"],
                                               "run_id": run["run_id"]}), encoding="utf-8")
    print(text)
    return passed or run["smoke"]


# ------------------------------------------------------------------ register
def register(store: str, report: Path, out: Path | None = None) -> str | None:
    gate = json.loads((report / "gate.json").read_text(encoding="utf-8"))
    version = None
    if gate["smoke"]:
        print("smoke run: not registered")
    elif not gate["passed"]:
        raise SystemExit("gate failed: not registered")
    else:
        with tracking.session(store):
            version = str(tracking.register(gate["run_id"], tracking.CANDIDATE,
                                            description="passed the training gate").version)
        print(f"registered version {version} as '{tracking.CANDIDATE}'")
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "registered.json").write_text(json.dumps({"version": version, "run_id": gate["run_id"]}), encoding="utf-8")
    return version


# ------------------------------------------------------------------ deploy / promote
def deploy_version(store: str, version: str, models_uri: str, project: str, region: str, service: str,
                   http=None, metadata=None) -> dict:
    """Serve MLflow `version` (see src/line-classifier/deploy.py), then alias it "production"."""
    import deploy as cloud_deploy

    with tracking.session(store):
        v = tracking.get_version(version)
    print(f"version {version}: downloading its checkpoints from {v.source} to compute the fingerprint", flush=True)
    local = Path(tempfile.mkdtemp(prefix="deploy-"))
    files = {p.name: p for p in tracking.download_dir(v.source, local)}
    missing = [n for n in CHECKPOINTS if n not in files]
    if missing:
        raise SystemExit(f"version {version} has no {missing} under {v.source}")
    model_dir = files[CHECKPOINTS[0]].parent
    serving_uri = f"{models_uri.rstrip('/')}/serving/mlflow-v{version}"
    source = v.source.rstrip("/")
    facts = cloud_deploy.deploy(model_dir, serving_uri, f"mlflow-v{version}", project, region, service,
                                publish=lambda name, dst: tracking.copy_uri(f"{source}/{name}", dst), http=http,
                                **({"metadata": metadata} if metadata else {}))
    with tracking.session(store):
        tracking.set_alias(tracking.PRODUCTION, version)
        c = tracking.client()
        for k, val in facts.items():
            c.set_model_version_tag(tracking.MODEL, version, f"deployed_{k}", str(val))
        c.set_model_version_tag(tracking.MODEL, version, "deployed_at", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    print(f"version {version} is 'production', served by revision {facts['revision']}")
    return facts


def deploy(store: str, registered: Path, models_uri: str, project: str, region: str, service: str,
           enabled: bool = True) -> dict | None:
    reg = json.loads((registered / "registered.json").read_text(encoding="utf-8"))
    if reg["version"] is None:
        print("nothing was registered (smoke run): nothing to deploy")
        return None
    if not enabled:
        print(f"auto deploy is off: version {reg['version']} stays '{tracking.CANDIDATE}'")
        return None
    return deploy_version(store, reg["version"], models_uri, project, region, service)


def main(argv=None) -> int:
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--data", required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("baseline")
    p.add_argument("--store", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--models-uri", required=True)
    p = sub.add_parser("train")
    p.add_argument("--store", required=True)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", default="", help="non-empty: 12 JDs, 1 epoch, 1 seed (checks the plumbing)")
    p.add_argument("--base-model", default="")
    p = sub.add_parser("evaluate")
    p.add_argument("--store", required=True)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("register")
    p.add_argument("--store", required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--out", type=Path)
    for name in ("deploy", "promote"):
        p = sub.add_parser(name)
        p.add_argument("--store", required=True)
        p.add_argument("--models-uri", required=True)
        p.add_argument("--project", required=True)
        p.add_argument("--region", required=True)
        p.add_argument("--service", required=True)
        if name == "deploy":
            p.add_argument("--registered", type=Path, required=True)
            p.add_argument("--enabled", default="true")
        else:
            p.add_argument("--version", required=True)
    a = cli.parse_args(argv)
    if a.cmd == "prepare":
        prepare(a.data, a.out)
    elif a.cmd == "baseline":
        baseline(a.store, a.data, a.models_uri)
    elif a.cmd == "train":
        train(a.store, a.prepared, a.out, smoke=bool(a.smoke and a.smoke.lower() not in ("0", "false")),
              **({"base_model": a.base_model} if a.base_model else {}))
    elif a.cmd == "evaluate":
        if not evaluate(a.store, a.prepared, a.model, a.out):
            return 1
    elif a.cmd == "register":
        register(a.store, a.report, a.out)
    elif a.cmd == "deploy":
        deploy(a.store, a.registered, a.models_uri, a.project, a.region, a.service,
               enabled=a.enabled.lower() not in ("", "0", "false", "no"))
    elif a.cmd == "promote":
        deploy_version(a.store, a.version, a.models_uri, a.project, a.region, a.service)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
