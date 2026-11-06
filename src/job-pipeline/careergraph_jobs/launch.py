"""Cloud Run Job entry point: ingest latest export and launch the Vertex pipeline."""

from __future__ import annotations

import re
from datetime import datetime, timezone

from .ingest import ingest
from .storage import ObjectStore


def launch(store: ObjectStore, *, project: str, region: str, model: str,
           template_path: str, pipeline_root: str, service_account: str,
           run_id: str | None = None, max_export_age_hours: int = 36) -> dict:
    latest = store.read_json("exports/latest.json")["run_id"]
    source_manifest = store.read_json(f"exports/{latest}/manifest.json")
    exported_at = datetime.fromisoformat(source_manifest["exported_at"].replace("Z", "+00:00"))
    age_hours = (datetime.now(timezone.utc) - exported_at).total_seconds() / 3600
    if age_hours < 0 or age_hours > max_export_age_hours:
        raise ValueError(f"Tracker export is not fresh: {age_hours:.1f} hours old")
    if not any(status == "success" for status in source_manifest["companies"].values()):
        raise ValueError("No successful Tracker company poll in latest export")
    run_id = run_id or "run_" + re.sub(r"[^A-Za-z0-9_-]", "_", latest)
    ingest_result = ingest(store, latest, run_id)
    if store.exists(f"runs/{run_id}/pipeline_job.json"):
        return store.read_json(f"runs/{run_id}/pipeline_job.json")
    from google.cloud import aiplatform

    aiplatform.init(project=project, location=region, staging_bucket=pipeline_root)
    job = aiplatform.PipelineJob(
        display_name=f"careergraph-{run_id}", template_path=template_path,
        pipeline_root=pipeline_root,
        parameter_values={"store": store.root, "run_id": run_id, "model": model, "project": project},
        enable_caching=False,
    )
    job.submit(service_account=service_account)
    result = {"run_id": run_id, "tracker_run_id": latest, "pipeline_job": job.resource_name,
              "source_job_count": ingest_result["job_count"]}
    store.write_json(f"runs/{run_id}/pipeline_job.json", result, create_only=False)
    return result
