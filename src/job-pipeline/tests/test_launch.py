"""Launcher retries must not create a second Vertex pipeline job."""

from __future__ import annotations

from datetime import datetime, timezone

from google.api_core.exceptions import AlreadyExists

from careergraph_jobs.launch import default_run_id, launch
from careergraph_jobs.storage import ObjectStore


def test_default_run_id_is_the_utc_date():
    assert default_run_id(datetime(2026, 12, 11, 3, 0, tzinfo=timezone.utc)) == "run_2026-12-11"


def test_retry_after_submit_uses_existing_vertex_job(tmp_path, monkeypatch):
    store = ObjectStore(str(tmp_path))

    from google.cloud import aiplatform

    submitted = set()
    created = []

    class FakePipelineJob:
        def __init__(self, **kwargs):
            self.job_id = kwargs["job_id"]
            self.resource_name = f"projects/p/locations/us-central1/pipelineJobs/{self.job_id}"
            created.append(self.job_id)
            if "parameter_values" in kwargs:
                assert kwargs["parameter_values"]["classifier_url"] == "https://classifier.example"
                assert kwargs["parameter_values"]["run_id"] == "run_2026-12-11"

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

    kwargs = dict(project="p", region="us-central1", model="parser-model", run_id="run_2026-12-11",
                  classifier_url="https://classifier.example",
                  template_path="gs://bucket/spec.yaml", pipeline_root="gs://bucket/root",
                  service_account="runtime@p.iam.gserviceaccount.com")
    first = launch(store, **kwargs)
    marker = "runs/run_2026-12-11/pipeline_job.json"
    assert store.read_json(marker) == first
    (tmp_path / marker).unlink()  # Simulate a crash after Vertex accepted the job.

    retried = launch(store, **kwargs)
    assert retried == first
    assert len(submitted) == 1
    assert len(created) == 3  # New object, retry object, fetched existing object.
    assert launch(store, **kwargs) == first  # Marker fast path.
    assert len(submitted) == 1


def test_second_attempt_is_a_new_vertex_job_that_can_accept_a_red_run(tmp_path, monkeypatch):
    from google.cloud import aiplatform

    jobs = []

    class FakePipelineJob:
        def __init__(self, **kwargs):
            jobs.append(kwargs)
            self.resource_name = "projects/p/locations/us-central1/pipelineJobs/" + kwargs["job_id"]

        def submit(self, *, service_account):
            pass

    monkeypatch.setattr(aiplatform, "init", lambda **kwargs: None)
    monkeypatch.setattr(aiplatform, "PipelineJob", FakePipelineJob)
    store = ObjectStore(str(tmp_path))
    kwargs = dict(project="p", region="us-central1", model="m", run_id="run_2026-12-12",
                  classifier_url="https://c.example", template_path="gs://b/spec.yaml",
                  pipeline_root="gs://b/root", service_account="sa@p.iam.gserviceaccount.com")
    first = launch(store, **kwargs)
    second = launch(store, **kwargs, attempt=2, accept_degraded=True)
    assert first["pipeline_job"] != second["pipeline_job"] and second["pipeline_job"].endswith("-a2")
    assert jobs[0]["parameter_values"]["accept_degraded"] == ""
    assert jobs[1]["parameter_values"]["accept_degraded"] == "true"
    assert jobs[1]["parameter_values"]["run_id"] == "run_2026-12-12"     # same data, collect is reused
    assert store.exists("runs/run_2026-12-12/pipeline_job-a2.json")
