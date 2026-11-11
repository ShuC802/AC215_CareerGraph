"""Source slicing and opt-in real pgvector checks, using deterministic vectors."""

import hashlib
import os
import sys
import uuid
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src" / "retrieval"))
import chunk_store as store  # noqa: E402


def job(job_id="a", text="Python and SQL", snapshot="s1", title="Data Scientist"):
    return {"job_id": job_id, "snapshot_id": snapshot, "title": title,
            "description_text": text,
            "content_hash": "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()}


def vector(x=1.0, y=0.0):
    return [x, y] + [0.0] * 766


@pytest.mark.parametrize("length,starts", [(1, [0]), (1500, [0]), (1501, [0, 1300]),
                                          (2800, [0, 1300]), (2801, [0, 1300, 2600])])
def test_chunks_preserve_exact_source_and_cover_every_character(length, starts):
    text = ("雪🙂 SQL\n" * length)[:length]
    source = job(text=text)
    chunks = store.corpus_chunks([source])
    assert [chunk["start_char"] for chunk in chunks] == starts
    assert [chunk["chunk_index"] for chunk in chunks] == list(range(len(chunks)))
    recovered = chunks[0]["text"] + "".join(chunk["text"][200:] for chunk in chunks[1:])
    assert recovered == text
    for chunk in chunks:
        assert chunk["text"] == text[chunk["start_char"]:chunk["end_char"]]
        assert chunk["end_char"] - chunk["start_char"] <= 1500
        assert chunk["content_hash"] == source["content_hash"]
        assert chunk["job_id"] == "a"
        assert chunk["snapshot_id"] == "s1"
        assert chunk["embedding_model"] == store.MODEL
        assert chunk["embedding_region"] == store.REGION
        assert chunk["dimensions"] == 768
        assert chunk["chunk_version"] == store.VERSION


def test_chunk_order_does_not_depend_on_catalog_order():
    jobs = [job("b"), job("a")]
    assert store.corpus_chunks(jobs) == store.corpus_chunks(list(reversed(jobs)))


@pytest.mark.parametrize("jobs,error", [([], "nonempty snapshot"),
    ([job(), job()], "Duplicate job_id"), ([job(), job("b", snapshot="s2")], "nonempty snapshot"),
    ([job(text=" \n")], "Empty description"), ([job(title="")], "Empty title"),
    ([job(job_id="")], "nonempty job_id"), ([job(snapshot="")], "nonempty snapshot"),
    ([{**job(), "content_hash": "sha256:stale"}], "Incorrect content_hash")])
def test_rejects_invalid_source(jobs, error):
    with pytest.raises(ValueError, match=error):
        store.corpus_chunks(jobs)


@pytest.mark.parametrize("values", [[1.0], vector(0, 0), vector(float("nan")),
                                   vector(float("inf")), vector("1"), vector(True)])
def test_rejects_invalid_vectors(values):
    with pytest.raises(ValueError):
        store.vector_literal(values)


def test_empty_selection_does_not_connect(monkeypatch):
    monkeypatch.setattr(store, "_connect", lambda _: pytest.fail("must not connect"))
    result = store.retrieve("unused", [job()], [], vector())
    assert result == {"version": store.VERSION, "model": store.MODEL, "region": store.REGION,
                      "dimensions": store.DIMENSIONS, "chunks": []}


@pytest.fixture
def database():
    url = os.environ.get("RETRIEVAL_TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set RETRIEVAL_TEST_DATABASE_URL for real pgvector checks")
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import make_conninfo
    from psycopg.rows import dict_row

    schema = "careergraph_chunks_test_" + uuid.uuid4().hex
    with psycopg.connect(url, autocommit=True, row_factory=dict_row) as db:
        db.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        db.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(schema)))
        scoped_url = make_conninfo(url, options=f"-c search_path={schema},public")
        try:
            yield scoped_url, db
        finally:
            db.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def test_pgvector_exact_ranking_scopes_snapshot_and_preserves_job_order(database):
    url, _ = database
    # Three chunks: weak, strongest, medium. The third must displace the first.
    long_text = "weak " + "x" * 1295 + "strong " + "x" * 1293 + "medium " + "x" * 300
    jobs = [job("a", long_text), job("b", "weak SQL"), job("excluded", "strong SQL")]

    def embed(text, title):
        assert title == "Data Scientist"
        return vector() if text.startswith("strong") else (
            vector(0.8, 0.6) if text.startswith("medium") else vector(0, 1))

    store.prepare(url, jobs, embed)
    store.prepare(url, [job("a", "strong unrelated snapshot", snapshot="s2")], embed)
    result = store.retrieve(url, jobs, ["b", "a"], vector())
    chunks = result["chunks"]
    assert [(chunk["job_id"], chunk["chunk_index"]) for chunk in chunks] == [("b", 0), ("a", 1), ("a", 2)]
    assert [chunk["similarity"] for chunk in chunks] == pytest.approx([0.0, 1.0, 0.8])
    for chunk in chunks:
        source = next(source for source in jobs if source["job_id"] == chunk["job_id"])
        assert chunk["snapshot_id"] == "s1"
        assert chunk["text"] == source["description_text"][chunk["start_char"]:chunk["end_char"]]


def test_pgvector_reuses_unchanged_and_reembeds_title_change(database):
    url, _ = database
    calls = []

    def embed(text, title):
        calls.append((text, title))
        return vector()

    jobs = [job("a", "x" * 2801), job("b")]
    assert store.prepare(url, jobs, embed) == {"jobs": 2, "chunks": 4, "embedded": 4, "reused": 0}
    assert len(calls) == 4
    calls.clear()
    assert store.prepare(url, jobs, embed) == {"jobs": 2, "chunks": 4, "embedded": 0, "reused": 4}
    assert calls == []
    jobs[1]["title"] = "Data Engineer"
    assert store.prepare(url, jobs, embed) == {"jobs": 2, "chunks": 4, "embedded": 1, "reused": 3}
    assert calls == [(jobs[1]["description_text"], "Data Engineer")]


@pytest.mark.parametrize("damage", [
    "DELETE FROM careergraph_jd_chunks WHERE job_id = 'a' AND chunk_index = 1",
    "UPDATE careergraph_jd_chunks SET content_hash = 'stale' WHERE job_id = 'a'",
    "UPDATE careergraph_jd_chunks SET embedding_model = 'other' WHERE job_id = 'a'",
    "UPDATE careergraph_jd_chunks SET embedding_region = 'other' WHERE job_id = 'a'",
    "UPDATE careergraph_jd_chunks SET dimensions = 3 WHERE job_id = 'a'",
    "UPDATE careergraph_jd_chunks SET chunk_version = 'old' WHERE job_id = 'a'",
    "UPDATE careergraph_jd_chunks SET text = 'tampered' WHERE job_id = 'a'",
])
def test_pgvector_rejects_incomplete_or_stale_selected_index(database, damage):
    url, db = database
    jobs = [job("a", "x" * 1501), job("b")]
    store.prepare(url, jobs, lambda text, title: vector())
    db.execute(damage)
    # Damage to an unselected job must not prevent retrieval for a current selected job.
    assert store.retrieve(url, jobs, ["b"], vector())["chunks"][0]["job_id"] == "b"
    with pytest.raises(ValueError, match="missing, stale, or incomplete"):
        store.retrieve(url, jobs, ["a"], vector())


def test_pgvector_failed_embedding_keeps_previous_complete_job(database):
    url, db = database
    original = [job("a", "old SQL")]
    store.prepare(url, original, lambda text, title: vector())
    before = db.execute("SELECT *, embedding::text AS stored_vector FROM careergraph_jd_chunks").fetchall()
    calls = []

    def fail_second(text, title):
        calls.append(text)
        if len(calls) == 2:
            raise RuntimeError("provider unavailable")
        return vector(0, 1)

    with pytest.raises(RuntimeError, match="provider unavailable"):
        store.prepare(url, [job("a", "x" * 1501)], fail_second)
    assert db.execute("SELECT *, embedding::text AS stored_vector FROM careergraph_jd_chunks").fetchall() == before
    assert store.retrieve(url, original, ["a"], vector())["chunks"][0]["text"] == "old SQL"


def test_pgvector_invalid_embedding_does_not_replace_previous_job(database):
    url, _ = database
    original = [job()]
    store.prepare(url, original, lambda text, title: vector())
    with pytest.raises(ValueError, match="finite numbers"):
        store.prepare(url, [job(text="changed SQL")], lambda text, title: vector(float("nan")))
    assert store.retrieve(url, original, ["a"], vector())["chunks"][0]["text"] == original[0]["description_text"]


def test_pgvector_missing_table_and_unindexed_job_are_rejected(database):
    url, _ = database
    with pytest.raises(ValueError, match="index is missing"):
        store.retrieve(url, [job()], ["a"], vector())
    store.prepare(url, [job("b")], lambda text, title: vector())
    with pytest.raises(ValueError, match="missing, stale, or incomplete"):
        store.retrieve(url, [job()], ["a"], vector())
