"""Small fixed retrieval catalog: prove filters, ranking, and stale-vector guard offline."""

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src" / "retrieval"))
import retrieve as retrieval  # noqa: E402


@pytest.fixture
def catalog(monkeypatch):
    jobs = [
        {"job_id": "ds-python", "snapshot_id": "s1", "title": "Data Scientist Python",
         "role_family": "DS", "level": "new_grad"},
        {"job_id": "ds-other", "snapshot_id": "s1", "title": "Data Scientist Other",
         "role_family": "DS", "level": "new_grad"},
        {"job_id": "da-python", "snapshot_id": "s1", "title": "Data Analyst Python",
         "role_family": "DA", "level": "new_grad"},
    ]
    jds = {job["job_id"]: {"requirements": [
        {"priority": "required", "source_quote": job["title"]}]} for job in jobs}
    vectors = {"ds-python": [1.0, 0.0, 0.0], "ds-other": [0.0, 1.0, 0.0],
               "da-python": [1.0, 0.0, 0.0]}
    index = {job["job_id"]: {"job_id": job["job_id"], "snapshot_id": "s1",
             "text_sha256": retrieval.text_hash(retrieval.job_text(job, jds[job["job_id"]])),
             "model": retrieval.MODEL, "dimensions": 3, "text_version": retrieval.TEXT_VERSION,
             "vector": vectors[job["job_id"]]} for job in jobs}
    monkeypatch.setattr(retrieval, "DIMENSIONS", 3)
    monkeypatch.setattr(retrieval, "load_catalog", lambda: (jobs, jds))
    monkeypatch.setattr(retrieval, "load_index", lambda path: index)
    monkeypatch.setattr(retrieval, "project_id", lambda: "test-project")
    monkeypatch.setattr(retrieval, "embed", lambda *args: ([1.0, 0.0, 0.0], {"seconds": 0}))
    return index


def test_shortlist_hard_filters_then_ranks(catalog):
    result = retrieval.shortlist(
        {"evidence": [{"source_text": "Python"}]},
        {"role_families": ["DS"], "levels": ["new_grad"]})
    assert result["pool_count"] == 2
    assert result["job_ids"] == ["ds-python"]
    assert result["groups"][0]["candidate_count"] == 1
    assert result["groups"][0]["candidates"][0]["similarity"] == 1.0


def test_shortlist_rejects_stale_job_vector(catalog, monkeypatch):
    catalog["ds-python"]["text_sha256"] = "old-parse"
    monkeypatch.setattr(retrieval, "embed", lambda *args: pytest.fail("must not embed a stale catalog"))
    with pytest.raises(ValueError, match="Missing or stale job vector"):
        retrieval.shortlist({"evidence": [{"source_text": "Python"}]},
                            {"role_families": ["DS"], "levels": ["new_grad"]})
