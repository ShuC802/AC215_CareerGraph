"""Small fixed retrieval catalog: prove filters, ranking, and stale-vector guard offline."""

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src" / "retrieval"))
import retrieve as retrieval  # noqa: E402


@pytest.fixture
def catalog(monkeypatch):
    monkeypatch.delenv("RETRIEVAL_DATABASE_URL", raising=False)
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


def test_chunk_context_preserves_ranking_and_reuses_query_vector(catalog, monkeypatch):
    import chunk_store

    resume = {"evidence": [{"source_text": "Python"}]}
    preferences = {"role_families": ["DS", "DA"], "levels": ["new_grad"]}
    baseline = retrieval.shortlist(resume, preferences)
    calls = []
    monkeypatch.setattr(retrieval, "embed", lambda *args: (
        calls.append(args) or [1.0, 0.0, 0.0], {"seconds": 0}))
    context = {"version": chunk_store.VERSION, "chunks": []}

    def retrieve_chunks(url, jobs, job_ids, vector):
        assert url == "postgresql://test"
        assert job_ids == baseline["job_ids"]
        assert vector == [1.0, 0.0, 0.0]
        return context

    monkeypatch.setattr(chunk_store, "retrieve", retrieve_chunks)
    result = retrieval.shortlist(resume, preferences, database_url="postgresql://test")
    assert result.pop("context") == context
    assert result == baseline
    assert len(calls) == 1
    assert calls[0][1] == "RETRIEVAL_QUERY"


def test_chunk_index_failure_is_visible(catalog, monkeypatch):
    import chunk_store

    def stale(*args):
        raise ValueError("Stale chunk index; run prepare-rag")

    monkeypatch.setattr(chunk_store, "retrieve", stale)
    with pytest.raises(ValueError, match="Stale chunk index"):
        retrieval.shortlist({"evidence": [{"source_text": "Python"}]},
                            {"role_families": ["DS"], "levels": ["new_grad"]},
                            database_url="postgresql://test")


@pytest.fixture
def ten_jobs(monkeypatch):
    """Ten DS jobs (k = 3). The embedding puts "torch" 8th; it is the only job that asks for the resume's skills."""
    monkeypatch.delenv("RETRIEVAL_DATABASE_URL", raising=False)
    ids = [f"j{i}" for i in range(1, 11)]
    jobs = [{"job_id": i, "snapshot_id": "s1", "title": f"Data Scientist {i}", "role_family": "DS",
             "level": "new_grad"} for i in ids]
    jobs[7]["job_id"] = ids[7] = "torch"
    jds = {i: {"requirements": [{"priority": "required", "source_quote": "Experience with Tableau",
                                 "skills_any_of": [{"raw": "Tableau"}]}]} for i in ids}
    jds["torch"] = {"requirements": [{"priority": "required", "source_quote": "Deep learning with PyTorch",
                                      "skills_any_of": [{"raw": "PyTorch"}]}]}
    index = {job["job_id"]: {"job_id": job["job_id"], "snapshot_id": "s1",
             "text_sha256": retrieval.text_hash(retrieval.job_text(job, jds[job["job_id"]])),
             "model": retrieval.MODEL, "dimensions": 2, "text_version": retrieval.TEXT_VERSION,
             "vector": [1.0 - n / 10, n / 10]} for n, job in enumerate(jobs)}
    monkeypatch.setattr(retrieval, "DIMENSIONS", 2)
    monkeypatch.setattr(retrieval, "load_catalog", lambda: (jobs, jds))
    monkeypatch.setattr(retrieval, "load_index", lambda path: index)
    monkeypatch.setattr(retrieval, "project_id", lambda: "test-project")
    monkeypatch.setattr(retrieval, "embed", lambda *args: ([1.0, 0.0], {"seconds": 0}))


def test_skills_bring_in_a_job_outside_the_embedding_top(ten_jobs):
    resume = {"evidence": [{"source_text": "Trained models in PyTorch"}], "skills_listed": [{"raw": "PyTorch"}]}
    result = retrieval.shortlist(resume, {"role_families": ["DS"], "levels": ["new_grad"]})
    group = result["groups"][0]
    assert group["candidate_count"] == 3 and group["rerank_count"] == 10       # the whole pool is ranked
    assert result["job_ids"] == ["torch", "j1", "j2"]
    torch = group["candidates"][0]
    assert torch["embedding_rank"] == 8 and torch["bm25_rank"] == 1 and torch["shared_skills"] == ["pytorch"]
    assert group["candidates"][1]["bm25_rank"] == 10                           # no shared skill: last on skills
    assert result["query_skills"] == ["pytorch"]


def test_a_resume_without_skills_is_ranked_by_the_embedding_alone(ten_jobs):
    result = retrieval.shortlist({"evidence": [{"source_text": "Led a team"}]},
                                 {"role_families": ["DS"], "levels": ["new_grad"]})
    assert result["job_ids"] == ["j1", "j2", "j3"]
    assert all(row["bm25_rank"] is None for row in result["groups"][0]["candidates"])


def test_query_text_adds_the_skills_section():
    resume = {"evidence": [{"source_text": "Built dashboards"}], "skills_listed": [{"raw": "SQL"}, {"raw": "Tableau"}]}
    assert retrieval.query_text(resume) == "Built dashboards\nSkills: SQL, Tableau"
    assert retrieval.query_text({"evidence": [{"source_text": "Built dashboards"}]}) == "Built dashboards"


def test_ties_share_a_rank():
    assert retrieval.ranks([3.0, 5.0, 3.0, 0.0]) == [2, 1, 2, 4]


def _catalog(monkeypatch, jobs, vectors, skill="Tableau"):
    monkeypatch.delenv("RETRIEVAL_DATABASE_URL", raising=False)
    jds = {j["job_id"]: {"requirements": [{"priority": "required", "source_quote": f"Experience with {skill}",
                                           "skills_any_of": [{"raw": skill}]}]} for j in jobs}
    index = {j["job_id"]: {"job_id": j["job_id"], "snapshot_id": "s1",
             "text_sha256": retrieval.text_hash(retrieval.job_text(j, jds[j["job_id"]])),
             "model": retrieval.MODEL, "dimensions": 2, "text_version": retrieval.TEXT_VERSION,
             "vector": vectors[j["job_id"]]} for j in jobs}
    monkeypatch.setattr(retrieval, "DIMENSIONS", 2)
    monkeypatch.setattr(retrieval, "load_catalog", lambda: (jobs, jds))
    monkeypatch.setattr(retrieval, "load_index", lambda path: index)
    monkeypatch.setattr(retrieval, "project_id", lambda: "test-project")
    monkeypatch.setattr(retrieval, "embed", lambda *args: ([1.0, 0.0], {"seconds": 0}))


def _job(job_id, level, company=None, title=None):
    return {"job_id": job_id, "snapshot_id": "s1", "company": company or job_id, "title": title or "Data Scientist",
            "role_family": "DS", "level": level}


def test_level_slots_follow_the_pool():
    assert retrieval.level_slots({"intern": 40, "new_grad": 92}, 20) == {"intern": 6, "new_grad": 14}
    assert retrieval.level_slots({"intern": 3, "new_grad": 97}, 20) == {"intern": 1, "new_grad": 19}   # never zero
    assert retrieval.level_slots({"intern": 0, "new_grad": 50}, 15) == {"new_grad": 15}
    assert sum(retrieval.level_slots({"intern": 5, "new_grad": 5}, 1).values()) == 1      # never more than k


def test_interns_closer_to_the_resume_do_not_take_new_grad_slots(monkeypatch):
    """10 jobs, k = 3: 3 interns (all closest to the resume) and 7 new-grad jobs -> 1 intern + 2 new grad."""
    jobs = [_job(f"i{n}", "intern") for n in range(3)] + [_job(f"g{n}", "new_grad") for n in range(7)]
    vectors = {j["job_id"]: ([1.0, 0.0] if j["level"] == "intern" else [1.0, 0.1 * (int(j["job_id"][1:]) + 1)])
               for j in jobs}
    _catalog(monkeypatch, jobs, vectors)
    resume = {"evidence": [{"source_text": "Built dashboards in Tableau"}], "skills_listed": [{"raw": "Tableau"}]}
    result = retrieval.shortlist(resume, {"role_families": ["DS"], "levels": ["intern", "new_grad"]})
    group = result["groups"][0]
    assert group["level_pool"] == {"intern": 3, "new_grad": 7} and group["level_slots"] == {"intern": 1, "new_grad": 2}
    assert sorted(row["level"] for row in group["candidates"]) == ["intern", "new_grad", "new_grad"]
    assert {"g0", "g1"} <= set(result["job_ids"])


def test_a_repeated_posting_takes_one_slot(monkeypatch):
    jobs = [_job("a1", "new_grad", "CapTech", "ML / Data Science Engineer"),
            _job("a2", "new_grad", "captech", "ML  /  data science engineer"),
            _job("b", "new_grad", "Other"), _job("c", "new_grad", "Third")] + \
        [_job(f"z{n}", "new_grad") for n in range(6)]
    vectors = {"a1": [1.0, 0.0], "a2": [1.0, 0.01], "b": [1.0, 0.2], "c": [1.0, 0.3]} | \
        {f"z{n}": [0.0, 1.0] for n in range(6)}
    _catalog(monkeypatch, jobs, vectors)
    resume = {"evidence": [{"source_text": "Built dashboards in Tableau"}], "skills_listed": [{"raw": "Tableau"}]}
    result = retrieval.shortlist(resume, {"role_families": ["DS"], "levels": ["new_grad"]})
    assert result["job_ids"] == ["a1", "b", "c"]                       # a2 is a1 again: the next job takes its slot
    assert result["groups"][0]["repeated_postings_skipped"] == ["a2"]


def test_query_text_leaves_out_experience_headers():
    resume = {"education": [{"source_text": "M.S. Health Data Science"}],
              "experience": [{"source_text": "Loadsmart   Data Science Intern   Jan 2026 - Apr 2026"}],
              "evidence": [{"source_text": "Built a YOLOv8 pipeline"}], "skills_listed": [{"raw": "PyTorch"}]}
    assert retrieval.query_text(resume) == "M.S. Health Data Science\nBuilt a YOLOv8 pipeline\nSkills: PyTorch"
