"""Unit tests for the credential-free (offline) shortlist: BM25 ranking with the same per-role caps."""

import json
import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src" / "retrieval"))
import retrieve  # noqa: E402

PROFILE = json.loads((REPO / "data" / "demo" / "sample_resume_profile.json").read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def no_cloud(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("offline mode must not call the embedding API")
    monkeypatch.setattr(retrieve, "embed", fail)
    monkeypatch.delenv("GCP_PROJECT_ID", raising=False)


def test_offline_shortlist_uses_bm25_with_role_caps():
    jobs, _ = retrieve.load_catalog()
    result = retrieve.shortlist(PROFILE, {"role_families": ["DA", "DE"], "levels": ["intern", "new_grad"]},
                                offline=True)
    assert result["mode"] == "offline-bm25" and result["embedding"] is None
    for group in result["groups"]:
        pool = [j for j in jobs if j["role_family"] == group["role_family"] and j["level"] in {"intern", "new_grad"}]
        assert group["pool_count"] == len(pool)
        assert len(group["candidates"]) == min(20, math.ceil(len(pool) * .30))
        scores = [row["bm25_score"] for row in group["candidates"]]
        assert scores == sorted(scores, reverse=True)
    assert len(result["job_ids"]) == len(set(result["job_ids"]))


def test_offline_shortlist_is_deterministic():
    prefs = {"role_families": ["DS"], "levels": ["new_grad"]}
    assert retrieve.shortlist(PROFILE, prefs, offline=True) == retrieve.shortlist(PROFILE, prefs, offline=True)


def test_offline_shortlist_with_no_matching_jobs_is_empty():
    result = retrieve.shortlist(PROFILE, {"role_families": ["DS"], "levels": ["nonexistent"]}, offline=True)
    assert result["job_ids"] == [] and result["pool_count"] == 0


def test_offline_shortlist_needs_resume_text():
    empty = {"resume_id": "r", "education": [], "projects": [], "skills": [], "experience": []}
    with pytest.raises(ValueError):
        retrieve.shortlist(empty, {"role_families": ["DS"], "levels": ["intern"]}, offline=True)
