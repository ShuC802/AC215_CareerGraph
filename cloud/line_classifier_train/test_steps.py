"""Tests for the training pipeline steps, with a local MLflow store (no GCP).

    uv run --project src/line-classifier --group dev pytest -q cloud/line_classifier_train

The real training (PyTorch) runs only in test_smoke_training, which is skipped without torch;
CI installs CPU torch and runs it with a tiny random BERT.
"""

from __future__ import annotations

import gzip
import json
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src" / "line-classifier"))

import steps  # noqa: E402
import tracking  # noqa: E402
import v5_data  # noqa: E402
import v5_eval  # noqa: E402

DATA = ROOT / "data" / "line-classifier" / "v5"


@pytest.fixture(scope="module")
def colab_preds():
    with gzip.open(DATA / steps.COLAB_PREDICTIONS, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


@pytest.fixture
def env(tmp_path):
    """A store, a prepared folder, and fake production checkpoints."""
    store, models = tmp_path / "mlflow", tmp_path / "models"
    models.mkdir()
    for name in steps.CHECKPOINTS:
        (models / name).write_bytes(b"prod-" + name.encode())
    prepared = tmp_path / "prepared"
    steps.prepare(str(DATA), prepared)
    return dict(store=str(store), models=str(models), prepared=prepared, tmp=tmp_path)


def fake_training(preds, shift=0.0):
    """Stand-in for v5_train.train: writes checkpoints, returns the Colab predictions (optionally degraded)."""
    def run(rows, label, out, **overrides):
        out.mkdir(parents=True, exist_ok=True)
        for name in steps.CHECKPOINTS:
            (out / name).write_bytes(b"new-" + name.encode())
        moved = [dict(p, **{k: max(0.0, p[k] - shift) for k in "GSI"}) for p in preds]
        hist = [dict(seed=s, epoch=e, loss=1 / e, val_f1=dict(G=.8, S=.8, I=.8), middle=500, low=.01, seconds=1.0)
                for s in (1, 2, 3) for e in (1, 2)]
        return {"history": hist, "picked": {1: 2, 2: 2, 3: 1}, "preds": moved, "device": "cpu",
                "config": {"base_model": "fake", "epochs": 2, "lr": 3e-5, "seeds": [1, 2, 3]}}
    return run


# ------------------------------------------------------------------ data
def test_prepare_records_hashes_and_counts(env):
    manifest = v5_data.verify(env["prepared"])
    assert manifest["lines_per_split"] == {"train": 24659, "val": 1786, "test": 1944}
    assert manifest["jobs_per_split"] == {"train": 468, "val": 35, "test": 36}
    assert set(manifest["data_sha256"]) == set(v5_data.DATA_FILES)


def test_verify_rejects_changed_files(env):
    (env["prepared"] / v5_data.LABELS).write_bytes(gzip.compress(b'{"job_id": "x", "labels": {}}\n'))
    with pytest.raises(v5_data.DataError, match="changed after prepare"):
        v5_data.verify(env["prepared"])


def test_a_jd_in_two_splits_is_rejected(tmp_path):
    rows = v5_data.read_jsonl_gz(DATA / v5_data.LINES)
    job = rows[0]["job_id"]
    other = next(r["split"] for r in rows if r["split"] != rows[0]["split"])
    for r in rows:
        if r["job_id"] == job:
            r["split"] = other
            break
    (tmp_path / v5_data.LINES).write_bytes(gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode()))
    shutil.copyfile(DATA / v5_data.LABELS, tmp_path / v5_data.LABELS)
    with pytest.raises(v5_data.DataError, match="more than one split"):
        v5_data.check(tmp_path)


# ------------------------------------------------------------------ evaluation
def test_evaluation_reproduces_the_colab_report(colab_preds):
    """G, I and any match report_v5.txt exactly; S differs only by the 4-decimal rounding of the saved scores."""
    rows, label = v5_data.load(DATA)
    m, _ = v5_eval.evaluate(rows, label, colab_preds)
    assert round(m["test_f1_G"], 3) == 0.947 and round(m["test_f1_I"], 3) == 0.902 and round(m["test_f1_any"], 3) == 0.903
    assert m["threshold_any"] == 0.95 and m["test_positives_any"] == 588
    assert abs(m["test_f1_S"] - 0.885) < 0.005
    assert m["band_drop_missed_any"] == 7


def test_gate_margins():
    prod = {"test_f1_any": .90, "test_f1_G": .95, "test_f1_S": .88, "test_f1_I": .90, "band_drop_missed_any": 7}
    ok, _ = v5_eval.gate(dict(prod, test_f1_any=.881, test_f1_S=.851, band_drop_missed_any=12), prod)
    assert ok
    for change in ({"test_f1_any": .879}, {"test_f1_G": .91}, {"band_drop_missed_any": 13}):
        ok, checks = v5_eval.gate(dict(prod, **change), prod)
        assert not ok and any("FAIL" in c for c in checks)
    assert v5_eval.gate(dict(prod), None)[0]


# ------------------------------------------------------------------ MLflow flow
def test_full_flow_baseline_train_evaluate_register_promote(env, colab_preds, monkeypatch):
    import mlflow
    import v5_train

    # baseline: version 1 = production, with the Colab curves and recomputed test metrics
    assert steps.baseline(env["store"], str(DATA), env["models"]) == "1"
    assert steps.baseline(env["store"], str(DATA), env["models"]) is None      # idempotent

    monkeypatch.setattr(v5_train, "train", fake_training(colab_preds))
    model, report = env["tmp"] / "model", env["tmp"] / "report"
    run_id = steps.train(env["store"], env["prepared"], model)
    assert steps.evaluate(env["store"], env["prepared"], model, report)
    gate = json.loads((report / "gate.json").read_text())
    assert gate["passed"] and gate["run_id"] == run_id
    assert steps.register(env["store"], report) == "2"

    with tracking.session(env["store"]):
        c = tracking.client()
        assert str(c.get_model_version_by_alias(tracking.MODEL, "production").version) == "1"
        assert str(c.get_model_version_by_alias(tracking.MODEL, "candidate").version) == "2"
        run = c.get_run(run_id)
        assert run.data.tags["gate"] == "pass" and run.data.metrics["gate_passed"] == 1.0
        assert len(c.get_metric_history(run_id, "seed1_val_f1_G")) == 2
        base = c.get_run(c.get_model_version(tracking.MODEL, "1").run_id)
        assert len(c.get_metric_history(base.info.run_id, "seed3_val_f1_I")) == 8      # parsed from report_v5.txt
        assert base.data.params["kept_epoch_seed1"] == "6"
        assert mlflow.get_tracking_uri().startswith("sqlite:///")

    steps.promote(env["store"], "2", env["models"])
    models = Path(env["models"])
    assert (models / steps.CHECKPOINTS[0]).read_bytes().startswith(b"new-")
    archived = list((models / "archive").glob(f"*-v1/{steps.CHECKPOINTS[0]}"))
    assert archived and archived[0].read_bytes().startswith(b"prod-")
    with tracking.session(env["store"]):
        assert str(tracking.version_by_alias("production").version) == "2"


def test_a_worse_model_is_logged_but_not_registered(env, colab_preds, monkeypatch):
    import v5_train

    steps.baseline(env["store"], str(DATA), env["models"])
    monkeypatch.setattr(v5_train, "train", fake_training(colab_preds, shift=0.3))
    model, report = env["tmp"] / "model", env["tmp"] / "report"
    run_id = steps.train(env["store"], env["prepared"], model)
    assert not steps.evaluate(env["store"], env["prepared"], model, report)
    with pytest.raises(SystemExit, match="gate failed"):
        steps.register(env["store"], report)
    with tracking.session(env["store"]):
        assert tracking.client().get_run(run_id).data.tags["gate"] == "fail"
        assert tracking.version_by_alias("candidate") is None


def test_concurrent_writers_fail_instead_of_losing_runs(tmp_path):
    store = str(tmp_path / "s")
    with tracking.session(store):
        pass
    with pytest.raises(tracking.ConcurrentWrite):
        with tracking.session(store):
            db = Path(store, "mlflow.db")
            db.write_bytes(db.read_bytes() + b"")          # same bytes: not a conflict
            Path(store, "mlflow.db").write_bytes(b"other writer")


def test_cli_routes_every_step(monkeypatch):
    calls = []
    for name in ("prepare", "baseline", "train", "evaluate", "register", "promote"):
        monkeypatch.setattr(steps, name, lambda *a, _n=name, **k: calls.append((_n, a, k)) or True)
    assert steps.main(["prepare", "--data", "gs://b/d", "--out", "o"]) == 0
    steps.main(["baseline", "--store", "s", "--data", "d", "--models-uri", "m"])
    steps.main(["train", "--store", "s", "--prepared", "p", "--out", "o", "--smoke", "true"])
    steps.main(["train", "--store", "s", "--prepared", "p", "--out", "o", "--smoke", ""])
    steps.main(["evaluate", "--store", "s", "--prepared", "p", "--model", "m", "--out", "o"])
    steps.main(["register", "--store", "s", "--report", "r"])
    steps.main(["promote", "--store", "s", "--version", "2", "--models-uri", "m"])
    assert [c[0] for c in calls] == ["prepare", "baseline", "train", "train", "evaluate", "register", "promote"]
    assert calls[2][2] == {"smoke": True} and calls[3][2] == {"smoke": False}
    monkeypatch.setattr(steps, "evaluate", lambda *a: False)
    assert steps.main(["evaluate", "--store", "s", "--prepared", "p", "--model", "m", "--out", "o"]) == 1


# ------------------------------------------------------------------ real training (CPU, tiny model)
def test_smoke_training(env):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    sys.path.insert(0, str(ROOT / "src" / "jd-parser"))
    import select_v5

    model, report = env["tmp"] / "model", env["tmp"] / "report"
    steps.train(env["store"], env["prepared"], model, smoke=True, base_model="prajjwal1/bert-tiny")
    steps.evaluate(env["store"], env["prepared"], model, report)
    assert steps.register(env["store"], report) is None                     # smoke runs are never registered
    m = select_v5.load_models([str(model / "model" / "model3label_v5_s1.pt")], device="cpu")  # serving loads it
    assert len(m.nets) == 1 and m.max_len == 128
