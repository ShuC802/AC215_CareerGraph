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


class FakeCloud:
    """Cloud Run v2 + Vertex pipelineJobs, as far as deploy.py uses them; /metadata hashes the served folder."""

    def __init__(self, busy_polls=0, serve_wrong=False):
        self.revision, self.busy_polls, self.serve_wrong = 1, busy_polls, serve_wrong
        self.svc = {"name": "projects/p/locations/us-central1/services/svc", "uri": "https://svc.run.app",
                    "latestReadyRevision": "projects/p/locations/us-central1/services/svc/revisions/svc-00001",
                    "template": {"revision": "svc-00001", "containers": [{"image": "img", "env": [{"name": "MODEL_URI", "value": "old"}]}]},
                    "traffic": [{"type": "TRAFFIC_TARGET_ALLOCATION_TYPE_LATEST", "percent": 100}], "ingress": "INGRESS_TRAFFIC_ALL"}
        self.patches = []

    class R:
        def __init__(self, body, code=200):
            self.body, self.status_code, self.text = body, code, json.dumps(body)

        def json(self):
            return self.body

        def raise_for_status(self):
            assert self.status_code < 400

    def get(self, url, params=None):
        if "pipelineJobs" in url:
            busy = self.busy_polls > 0
            self.busy_polls -= 1
            return self.R({"pipelineJobs": [{"displayName": "careergraph-daily-run-x", "state": "PIPELINE_STATE_RUNNING" if busy else "PIPELINE_STATE_SUCCEEDED",
                                             "pipelineSpec": {"pipelineInfo": {"name": "careergraph-daily"}}}]})
        if "operations" in url:
            return self.R({"name": "projects/p/locations/us-central1/operations/op", "done": True})
        return self.R(json.loads(json.dumps(self.svc)))

    def patch(self, url, json=None):
        assert "revision" not in json["template"]          # Cloud Run must name the new revision
        assert json["ingress"] == "INGRESS_TRAFFIC_ALL"      # untouched settings are sent back
        self.patches.append(json)
        t = json["traffic"][0]
        if t["type"].endswith("LATEST"):
            self.revision += 1
            self.svc["template"] = json["template"]
            self.svc["latestReadyRevision"] = f"projects/p/locations/us-central1/services/svc/revisions/svc-{self.revision:05d}"
            self.served = {e["name"]: e["value"] for e in json["template"]["containers"][0]["env"]}["MODEL_URI"]
        else:
            self.svc["routed_to"] = t["revision"]
        self.svc["traffic"] = json["traffic"]
        return self.R({"name": "projects/p/locations/us-central1/operations/op", "done": False})

    def env(self):
        return {e["name"]: e["value"] for e in self.svc["template"]["containers"][0]["env"]}["MODEL_URI"]

    def metadata(self, url):
        import deploy
        return "wrong" if self.serve_wrong else deploy.fingerprint(Path(self.served))

    def kwargs(self):
        return {"http": self, "metadata": self.metadata}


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
    prod = {"test_f1_any": .90, "test_f1_G": .95, "test_f1_S": .88, "test_f1_I": .90, "band_drop_missed_any": 7,
            "band_llm_any": 256}
    ok, _ = v5_eval.gate(dict(prod, test_f1_any=.881, test_f1_S=.851, band_drop_missed_any=12, band_llm_any=281), prod)
    assert ok
    # 304 vs 256 (+19%) is today's Vertex run: same F1, more LLM calls -> not deployed
    for change in ({"test_f1_any": .879}, {"test_f1_G": .91}, {"band_drop_missed_any": 13}, {"band_llm_any": 304}):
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
    assert steps.register(env["store"], report, env["tmp"] / "registered") == "2"
    assert json.loads((env["tmp"] / "registered" / "registered.json").read_text())["version"] == "2"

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

    fake = FakeCloud()
    facts = steps.deploy_version(env["store"], "2", env["models"], "p", "us-central1", "svc", **fake.kwargs())
    serving = Path(env["models"], "serving", "mlflow-v2")
    assert (serving / steps.CHECKPOINTS[0]).read_bytes().startswith(b"new-")
    assert (Path(env["models"]) / steps.CHECKPOINTS[0]).read_bytes().startswith(b"prod-")   # never overwritten
    assert fake.env() == str(serving) and facts["revision"] == "svc-00002" and facts["previous_revision"] == "svc-00001"
    with tracking.session(env["store"]):
        assert str(tracking.version_by_alias("production").version) == "2"
        tags = tracking.client().get_model_version(tracking.MODEL, "2").tags
        assert tags["deployed_revision"] == "svc-00002" and tags["deployed_model_uri"] == str(serving)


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
    for name in ("prepare", "baseline", "train", "evaluate", "register", "deploy", "deploy_version"):
        monkeypatch.setattr(steps, name, lambda *a, _n=name, **k: calls.append((_n, a, k)) or True)
    assert steps.main(["prepare", "--data", "gs://b/d", "--out", "o"]) == 0
    steps.main(["baseline", "--store", "s", "--data", "d", "--models-uri", "m"])
    steps.main(["train", "--store", "s", "--prepared", "p", "--out", "o", "--smoke", "true"])
    steps.main(["train", "--store", "s", "--prepared", "p", "--out", "o", "--smoke", ""])
    steps.main(["evaluate", "--store", "s", "--prepared", "p", "--model", "m", "--out", "o"])
    steps.main(["register", "--store", "s", "--report", "r"])
    cloud = ["--models-uri", "m", "--project", "p", "--region", "r", "--service", "svc"]
    steps.main(["deploy", "--store", "s", "--registered", "g", "--enabled", "", *cloud])
    steps.main(["promote", "--store", "s", "--version", "1", *cloud])
    assert [c[0] for c in calls] == ["prepare", "baseline", "train", "train", "evaluate", "register", "deploy",
                                     "deploy_version"]
    assert calls[6][2] == {"enabled": False} and calls[7][1][1] == "1"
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
    assert steps.register(env["store"], report, env["tmp"] / "reg") is None   # smoke runs are never registered
    assert steps.deploy(env["store"], env["tmp"] / "reg", env["models"], "p", "r", "svc") is None
    m = select_v5.load_models([str(model / "model" / "model3label_v5_s1.pt")], device="cpu")  # serving loads it
    assert len(m.nets) == 1 and m.max_len == 128


# ------------------------------------------------------------------ deploy (src/line-classifier/deploy.py)
def _ckpts(folder: Path, tag: bytes) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name in steps.CHECKPOINTS:
        (folder / name).write_bytes(tag + name.encode())
    return folder


def test_deploy_waits_for_the_daily_run_then_serves_and_verifies(tmp_path):
    import deploy

    fake, waits = FakeCloud(busy_polls=2), []
    m = _ckpts(tmp_path / "m", b"new-")
    facts = deploy.deploy(m, str(tmp_path / "serving" / "mlflow-v3"), "mlflow-v3", "p", "us-central1", "svc",
                          publish=lambda n, dst: tracking.copy_uri(str(m / n), dst), sleep=waits.append, **fake.kwargs())
    assert waits[:2] == [120, 120]                                # two polls while the daily run was busy
    assert facts["fingerprint"] == deploy.fingerprint(tmp_path / "m") and facts["revision"] == "svc-00002"
    assert fake.patches[0]["template"]["labels"]["model"] == "mlflow-v3"
    assert len(fake.patches) == 1


def test_failed_verification_routes_traffic_back(tmp_path):
    import deploy

    fake = FakeCloud(serve_wrong=True)
    with pytest.raises(deploy.DeployError, match="expected"):
        m = _ckpts(tmp_path / "m", b"new-")
        deploy.deploy(m, str(tmp_path / "serving" / "x"), "x", "p", "us-central1", "svc",
                      publish=lambda n, dst: tracking.copy_uri(str(m / n), dst), sleep=lambda s: None, **fake.kwargs())
    assert fake.svc["routed_to"] == "svc-00001"                   # previous revision gets 100% again


def test_a_stuck_daily_run_stops_the_deploy(tmp_path):
    import deploy

    with pytest.raises(deploy.DeployError, match="still in progress"):
        deploy.wait_for_daily_run(FakeCloud(busy_polls=99), "p", "r", max_minutes=0, sleep=lambda s: None)
