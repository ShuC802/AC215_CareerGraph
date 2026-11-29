"""Launcher retries must not create a second Vertex pipeline job."""

from __future__ import annotations

from datetime import datetime, timezone

from google.api_core.exceptions import AlreadyExists
import pytest

from careergraph_jobs.launch import launch
from careergraph_jobs.storage import ObjectStore


@pytest.mark.parametrize("mode", ["preprocess", "preprocess-parse"])
def test_retry_after_submit_uses_existing_vertex_job(tmp_path, monkeypatch, mode):
    store = ObjectStore(str(tmp_path))
    store.write_json("exports/latest.json", {"run_id": "tracker-2026-11-06"})
    store.write_json("exports/tracker-2026-11-06/manifest.json", {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "companies": {"Example": "success"},
        "job_count": 1,
    })

    from google.cloud import aiplatform

    submitted = set()
    created = []

    class FakePipelineJob:
        def __init__(self, **kwargs):
            self.job_id = kwargs["job_id"]
            self.resource_name = f"projects/p/locations/us-central1/pipelineJobs/{self.job_id}"
            created.append(self.job_id)
            if "parameter_values" in kwargs and mode == "preprocess-parse":
                assert kwargs["parameter_values"]["classifier_url"] == "https://classifier.example"
                assert not any("adapter" in key for key in kwargs["parameter_values"])

        def submit(self, *, service_account):
            if self.job_id in submitted:
                raise AlreadyExists("existing pipeline")
            submitted.add(self.job_id)

        @classmethod
        def get(cls, job_id, *, project, location):
            assert job_id in submitted
            return cls(job_id=job_id)

    monkeypatch.setattr(aiplatform, "init", lambda **kwargs: None)
    monkeypatch.setattr(aiplatform, "PipelineJob", FakePipelineJob)

    kwargs = dict(project="p", region="us-central1", model="parser-model", mode=mode,
                  classifier_url="https://classifier.example",
                  template_path="gs://bucket/spec.yaml", pipeline_root="gs://bucket/root",
                  service_account="runtime@p.iam.gserviceaccount.com")
    first = launch(store, **kwargs)
    marker = f"runs/run_tracker-2026-11-06/pipeline_job_{mode}.json"
    assert store.read_json(marker) == first
    (tmp_path / marker).unlink()  # Simulate a crash after Vertex accepted the job.

    retried = launch(store, **kwargs)
    assert retried == first
    assert len(submitted) == 1
    assert len(created) == 3  # New object, retry object, fetched existing object.
    assert launch(store, **kwargs) == first  # Marker fast path.
    assert len(submitted) == 1
