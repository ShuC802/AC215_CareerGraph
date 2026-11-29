"""Cloud Run Job entry point: submit one Vertex pipeline for a fresh export."""

from __future__ import annotations

import re
from hashlib import sha256
from datetime import datetime, timezone

from .ingest import ingest
from .storage import ObjectStore


def launch(store: ObjectStore, *, project: str, region: str, model: str | None,
           template_path: str, pipeline_root: str, service_account: str,
           run_id: str | None = None, mode: str = "preprocess",
           max_export_age_hours: int = 36, classifier_url: str | None = None,
           adapter: str | None = None, adapter_version: str | None = None,
           classifier_backup_url: str | None = None) -> dict:
    if mode not in {"preprocess", "full", "preprocess-parse"}:
        raise ValueError("Unsupported pipeline mode")
    if mode == "full" and not model:
        raise ValueError("Full pipeline requires a parser model")
    if mode == "preprocess-parse" and not all([model, classifier_url, adapter, adapter_version]):
        raise ValueError("Preprocess-parse requires a model, classifier URL and step-D adapter/version")
    latest = store.read_json("exports/latest.json")["run_id"]
    source_manifest = store.read_json(f"exports/{latest}/manifest.json")
    exported_at = datetime.fromisoformat(source_manifest["exported_at"].replace("Z", "+00:00"))
    age_hours = (datetime.now(timezone.utc) - exported_at).total_seconds() / 3600
    if age_hours < 0 or age_hours > max_export_age_hours:
        raise ValueError(f"Tracker export is not fresh: {age_hours:.1f} hours old")
    if not any(status == "success" for status in source_manifest["companies"].values()):
        raise ValueError("No successful Tracker company poll in latest export")
    run_id = run_id or "run_" + re.sub(r"[^A-Za-z0-9_-]", "_", latest)
    if mode == "full":
        ingest(store, latest, run_id)  # Preserve the older full-mode entry point.
    marker = f"runs/{run_id}/pipeline_job_{mode}.json"
    if store.exists(marker):
        saved = store.read_json(marker)
        if saved["tracker_run_id"] != latest:
            raise ValueError("Run ID already belongs to a different Tracker export")
        return saved
    from google.cloud import aiplatform

    aiplatform.init(project=project, location=region, staging_bucket=pipeline_root)
    parameters = {"store": store.root, "run_id": run_id, "tracker_run_id": latest}
    if mode == "full":
        parameters = {"store": store.root, "run_id": run_id,
                      "model": model, "project": project}
    elif mode == "preprocess-parse":
        parameters.update(model=model, project=project, classifier_url=classifier_url,
                          adapter_spec=adapter, adapter_version=adapter_version,
                          classifier_backup_url=classifier_backup_url or "")
    # A stable Vertex ID closes the gap between submit() and the GCS marker:
    # a retried launcher can find the already-created pipeline job.
    slug = re.sub(r"[^a-z0-9-]+", "-", run_id.lower()).strip("-")
    digest = sha256(run_id.encode()).hexdigest()[:12]
    prefix = f"careergraph-{mode}-"
    job_id = prefix + slug[:min(90, 128 - len(prefix) - 13)].rstrip("-") + "-" + digest
    job = aiplatform.PipelineJob(
        display_name=f"careergraph-{run_id}", template_path=template_path,
        job_id=job_id,
        pipeline_root=pipeline_root,
        parameter_values=parameters,
        enable_caching=False,
    )
    from google.api_core.exceptions import AlreadyExists

    try:
        job.submit(service_account=service_account)
    except AlreadyExists:
        job = aiplatform.PipelineJob.get(job_id, project=project, location=region)
    result = {"run_id": run_id, "tracker_run_id": latest, "mode": mode,
              "pipeline_job": job.resource_name,
              "source_job_count": source_manifest["job_count"]}
    store.write_json(marker, result, create_only=False)
    return result
