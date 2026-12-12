"""submit_line_classifier.py with a fake Vertex AI library: what is submitted, and how the gate result
becomes the exit code that turns the GitHub workflow green or red. No cloud calls."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import submit_line_classifier as submit  # noqa: E402

ARGS = ["--template", "/tmp/pipeline.yaml", "--project", "demo-project", "--region", "us-central1",
        "--pipeline-root", "gs://demo-bucket/vertex-pipelines",
        "--service-account", "runner@demo-project.iam.gserviceaccount.com",
        "--commit", "53D2B52A7B2412ED22AC8CF9339D28D03B7C3CEE", "--attempt", "2"]


class FakeVertex:
    """Records init and PipelineJob calls; wait() raises when the run should fail."""

    def __init__(self, fail_with: Exception | None = None):
        self.fail_with = fail_with
        self.inited = None
        self.jobs = []
        vertex = self

        class PipelineJob:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.service_account = None
                self.waited = False
                vertex.jobs.append(self)

            def submit(self, service_account):
                self.service_account = service_account

            def wait(self):
                self.waited = True
                if vertex.fail_with:
                    raise vertex.fail_with

        self.PipelineJob = PipelineJob

    def init(self, **kwargs):
        self.inited = kwargs


def test_a_passing_run_submits_the_compiled_pipeline_with_the_gate(monkeypatch, tmp_path, capsys):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    vertex = FakeVertex()
    assert submit.main(ARGS + ["--min-f1", "0.9"], aiplatform=vertex) == 0

    assert vertex.inited == {"project": "demo-project", "location": "us-central1",
                             "staging_bucket": "gs://demo-bucket/vertex-pipelines"}
    job = vertex.jobs[0]
    assert job.kwargs["template_path"] == "/tmp/pipeline.yaml"
    assert job.kwargs["parameter_values"] == {"min_f1": 0.9}
    assert job.kwargs["enable_caching"] is False                 # a retrain must never reuse an old model
    assert job.kwargs["job_id"] == "line-classifier-53d2b52a7b24-2"
    assert job.kwargs["labels"]["source_commit"] == "53d2b52a7b24"
    assert job.service_account == "runner@demo-project.iam.gserviceaccount.com"
    assert job.waited                                             # the workflow waits for the gate result
    text = summary.read_text(encoding="utf-8")
    assert "PASSED" in text and "at least 0.9" in text
    assert "pipelines/runs/line-classifier-53d2b52a7b24-2?project=demo-project" in text


def test_a_run_that_misses_the_f1_gate_exits_1(monkeypatch, tmp_path):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    vertex = FakeVertex(fail_with=RuntimeError("Job failed: evaluate: FAIL, test F1 0.85 is below the required 0.88"))
    assert submit.main(ARGS, aiplatform=vertex) == 1
    text = summary.read_text(encoding="utf-8")
    assert "FAILED" in text and "not** accepted" in text
    assert "test F1 0.85 is below the required 0.88" in text


def test_the_default_gate_is_0_88():
    vertex = FakeVertex()
    submit.main(ARGS, aiplatform=vertex)
    assert vertex.jobs[0].kwargs["parameter_values"] == {"min_f1": 0.88}


@pytest.mark.parametrize("value", ["0", "1.5", "-0.1"])
def test_an_impossible_gate_is_refused(value):
    with pytest.raises(SystemExit):
        submit.main(ARGS + ["--min-f1", value], aiplatform=FakeVertex())


def test_job_ids_are_valid_vertex_ids():
    assert submit.job_id("", "") == "line-classifier-manual-1"
    assert submit.job_id("ABC/def!123", "7") == "line-classifier-abcdef123-7"
