"""MLflow for the line classifier, with no server: the tracking database is one SQLite file in GCS.

    MLFLOW_STORE (e.g. gs://<bucket>/careergraph-v6/mlflow)
      mlflow.db      runs, params, metrics, registered model versions and aliases
      artifacts/     run files (checkpoints, predictions, reports), written straight to GCS

A step downloads mlflow.db, logs, and uploads it only if nobody else uploaded in between (GCS
generation match). Two writers at once therefore fail loudly instead of losing runs. To browse:
`bash scripts/setup.sh mlflow-ui` (copies mlflow.db and runs `mlflow ui` in Cloud Shell).
A local folder works as MLFLOW_STORE too (tests, laptops).

Registry: model "line-classifier-v5"; alias "production" = the checkpoints the classifier service
serves; "candidate" = the latest version that passed the training gate.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlparse

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

EXPERIMENT = "line-classifier-v5"
MODEL = "line-classifier-v5"
PRODUCTION, CANDIDATE = "production", "candidate"


class ConcurrentWrite(RuntimeError):
    """mlflow.db changed in the store while this step was using it."""


# ------------------------------------------------------------------ storage (gs:// or a local folder)
def _gcs(uri: str):
    from google.cloud import storage

    bucket, _, name = uri[len("gs://"):].partition("/")
    return storage.Client().bucket(bucket), name


def read_bytes(uri: str) -> tuple[bytes | None, int | str]:
    """(content or None, version token). The token is the GCS generation (0 if missing)."""
    if uri.startswith("gs://"):
        bucket, name = _gcs(uri)
        blob = bucket.get_blob(name)
        return (None, 0) if blob is None else (blob.download_as_bytes(if_generation_match=blob.generation), blob.generation)
    p = Path(uri)
    if not p.exists():
        return None, 0
    data = p.read_bytes()
    return data, hashlib.sha256(data).hexdigest()


def write_bytes(uri: str, data: bytes, if_version: int | str) -> None:
    if uri.startswith("gs://"):
        from google.api_core.exceptions import PreconditionFailed

        bucket, name = _gcs(uri)
        try:
            bucket.blob(name).upload_from_string(data, if_generation_match=if_version)
        except PreconditionFailed as e:
            raise ConcurrentWrite(f"{uri} was updated by another run; re-run this step") from e
        return
    p = Path(uri)
    if read_bytes(uri)[1] != if_version:
        raise ConcurrentWrite(f"{uri} was updated by another run; re-run this step")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def download_dir(uri: str, dest: Path) -> list[Path]:
    """Copy every file under uri (gs:// prefix or folder) into dest; return the local paths."""
    dest.mkdir(parents=True, exist_ok=True)
    if uri.startswith("gs://"):
        bucket, prefix = _gcs(uri.rstrip("/") + "/")
        out = []
        for blob in bucket.client.list_blobs(bucket, prefix=prefix):
            rel = blob.name[len(prefix):]
            if not rel or rel.endswith("/"):
                continue
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            blob.download_to_filename(dest / rel, timeout=600)
            out.append(dest / rel)
        return out
    src = Path(urlparse(uri).path) if uri.startswith("file:") else Path(uri)
    shutil.copytree(src, dest, dirs_exist_ok=True)
    return [dest / p.relative_to(src) for p in src.rglob("*") if p.is_file()]


def download_file(uri: str, dest: Path) -> bool:
    """Copy one file; False if it does not exist."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if uri.startswith("gs://"):
        bucket, name = _gcs(uri)
        blob = bucket.get_blob(name)
        if blob is None:
            return False
        blob.download_to_filename(dest, timeout=600)
        return True
    if not Path(uri).is_file():
        return False
    shutil.copyfile(uri, dest)
    return True


def upload_file(path: Path, uri: str) -> None:
    if uri.startswith("gs://"):
        bucket, name = _gcs(uri)
        blob = bucket.blob(name, chunk_size=16 * 1024 * 1024)    # resumable, 16 MB per request
        blob.upload_from_filename(path, timeout=600)
        return
    Path(uri).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, uri)


def copy_uri(src: str, dst: str) -> None:
    """Copy one object. gs:// to gs:// is done inside GCS (rewrite), so nothing passes through this machine."""
    if src.startswith("gs://") and dst.startswith("gs://"):
        src_bucket, src_name = _gcs(src)
        dst_bucket, dst_name = _gcs(dst)
        source, target = src_bucket.blob(src_name), dst_bucket.blob(dst_name)
        token, _, _ = target.rewrite(source, timeout=600)
        while token is not None:
            token, _, _ = target.rewrite(source, token=token, timeout=600)
        return
    local = Path(urlparse(src).path) if src.startswith("file:") else Path(src)
    if dst.startswith("gs://"):
        upload_file(local, dst)
        return
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(local, dst)


def _artifact_root(store: str) -> str:
    return f"{store.rstrip('/')}/artifacts" if store.startswith("gs://") else Path(store, "artifacts").resolve().as_uri()


# ------------------------------------------------------------------ MLflow
@contextmanager
def session(store: str):
    """Point MLflow at a local copy of <store>/mlflow.db; upload it back when the block ends.

    Yields the experiment id. The database is uploaded even if the block raises, so failed or
    gated runs stay visible; the exception is re-raised afterwards.
    """
    import mlflow

    db_uri = f"{store.rstrip('/')}/mlflow.db"
    data, version = read_bytes(db_uri)
    tmp = Path(tempfile.mkdtemp(prefix="mlflow-"))
    local = tmp / "mlflow.db"
    if data:
        local.write_bytes(data)
    mlflow.set_tracking_uri(f"sqlite:///{local}")
    mlflow.set_registry_uri(f"sqlite:///{local}")
    try:
        exp = mlflow.get_experiment_by_name(EXPERIMENT)
        exp_id = exp.experiment_id if exp else mlflow.create_experiment(EXPERIMENT, artifact_location=_artifact_root(store))
        yield exp_id
    finally:
        if mlflow.active_run():
            mlflow.end_run("FAILED")
        write_bytes(db_uri, local.read_bytes(), version)
        shutil.rmtree(tmp, ignore_errors=True)


def client():
    from mlflow import MlflowClient

    return MlflowClient()


def version_by_alias(alias: str):
    """The registered model version carrying `alias`, or None."""
    from mlflow.exceptions import MlflowException

    try:
        return client().get_model_version_by_alias(MODEL, alias)
    except MlflowException:
        return None


def metrics_of(version) -> dict | None:
    return None if version is None else dict(client().get_run(version.run_id).data.metrics)


def register(run_id: str, alias: str, description: str = ""):
    """Register the run's `model/` folder as a new version of MODEL and give it `alias`."""
    from mlflow.exceptions import MlflowException

    c = client()
    try:
        c.get_registered_model(MODEL)
    except MlflowException:
        c.create_registered_model(MODEL, description="v5 JD line classifier (G/S/I), 3 seeds averaged")
    source = c.get_run(run_id).info.artifact_uri.rstrip("/") + "/model"
    version = c.create_model_version(MODEL, source=source, run_id=run_id, description=description)
    c.set_registered_model_alias(MODEL, alias, version.version)
    return version


def set_alias(alias: str, version: str) -> None:
    client().set_registered_model_alias(MODEL, alias, version)


def get_version(version: str):
    return client().get_model_version(MODEL, version)
