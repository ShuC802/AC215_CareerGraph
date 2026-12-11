"""publish-parsed: a v6 parsing run becomes a release the app can read unchanged."""
from pathlib import Path
import sys

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from careergraph_jobs.contract import sha256  # noqa: E402
from careergraph_jobs.storage import jsonl  # noqa: E402
from careergraph_jobs.parse_contract import ParseConfig  # noqa: E402
from careergraph_jobs.parse_storage import ParseStore  # noqa: E402
from careergraph_jobs.prepared_parsing import parse_prepared_run  # noqa: E402
from careergraph_jobs.release import publish_parsed  # noqa: E402
from careergraph_jobs.storage import ObjectStore  # noqa: E402
from models import JDRequirements, Job  # noqa: E402
from retrieve import DIMENSIONS, load_catalog  # noqa: E402
from fake_llm import v6_llm  # noqa: E402
from test_classifier import endpoint as classifier_endpoint  # noqa: E402

SNAP = "snap_2026-11-29_run_test"
JDS = {
    "plain": ("Data Scientist", "Requirements\nProficiency in SQL\nExperience with Python"),
    "senior": ("Data Scientist", "Requirements\n5+ years of professional experience in data science\nProficiency in SQL"),
    "intern": ("Data Science Intern", "Requirements\nProficiency in SQL"),
}


def queue_job(key):
    title, text = JDS[key]
    return {"job_id": f"job_{key}", "snapshot_id": SNAP,
            "source": {"ats": "greenhouse", "source_job_id": key, "source_listing_id": None,
                       "url": f"https://example.com/{key}"},
            "company": "Acme", "title": title, "location": "New York, NY", "role_family": "DS", "level": None,
            "first_seen_at": "2026-11-20T00:00:00Z", "posted_at": None, "description_text": text,
            "content_hash": "sha256:" + sha256(text), "source_status": "OPEN", "lifecycle_status": "active"}


def setup(store, keys=("plain", "senior", "intern")):
    jobs = [queue_job(k) for k in keys]
    data = jsonl(jobs)
    store.write_bytes("runs/prep1/parse_queue.jsonl", data)
    store.write_json("runs/prep1/summary.json", {"run_id": "prep1", "parse_queue_key": "runs/prep1/parse_queue.jsonl",
                     "artifact_sha256": {"parse_queue": sha256(data)}, "lifecycle": {"parse_queue_count": len(jobs)}})
    store.write_json("prepared/current.json", {"run_id": "prep1"}, create_only=False)


def release_scores(text):
    if "years" in text:
        return (0.97, 0.01, 0.0)
    if text.startswith(("Proficiency", "Experience")):
        return (0.0, 0.98, 0.0)
    return (0.001, 0.001, 0.001)


def fake_embedder(calls):
    def embed(value, task, project, title):
        calls.append(title)
        return [0.1] * DIMENSIONS, {}
    return embed


@pytest.fixture
def parsed_run(tmp_path, monkeypatch):
    store = ParseStore(str(tmp_path))
    setup(store)
    with v6_llm() as llm, classifier_endpoint(score=release_scores) as service:
        monkeypatch.setenv("OPENAI_BASE_URL", llm["url"])
        monkeypatch.setenv("OPENAI_API_KEY", "fixture-only")
        summary = parse_prepared_run(store, ParseConfig(model="fixture-llm", classifier_url=service["url"]),
                                     parse_run_id="p1")
    return tmp_path, summary


def test_release_is_readable_by_the_app_and_handles_levels(parsed_run):
    root, summary = parsed_run
    store = ObjectStore(str(root))
    calls = []
    manifest = publish_parsed(store, parse_run_id="p1", embedder=fake_embedder(calls), project="p")
    assert store.read_json("live/current.json") == {"release_id": manifest["release_id"]}
    assert manifest["status_counts"] == {"published": 2, "excluded_experience": 1}
    jobs = store.read_json(manifest["jobs_key"])
    for job in jobs:
        Job.model_validate(job)  # exactly the app's strict schema
    levels = {j["job_id"]: j["level"] for j in jobs}
    assert levels == {"job_plain": "new_grad", "job_intern": "intern"}
    basis = {r["job_id"]: r["level_basis"] for r in
             map(__import__("json").loads, store.read_bytes(manifest["levels_key"]).decode().splitlines())}
    assert basis["job_plain"] == "unspecified"
    for line in store.read_bytes(manifest["parses_key"]).decode().splitlines():
        JDRequirements.model_validate_json(line)
    # The app's own loader accepts the files.
    folder = root / manifest["jobs_key"].rsplit("/", 1)[0]
    app_jobs, app_jds = load_catalog(folder / "jobs.json", folder / "jd_requirements.jsonl")
    assert len(app_jobs) == manifest["indexed_job_count"] == len(app_jds) == 2
    assert sorted(calls) == ["Data Science Intern", "Data Scientist"]
    # Idempotent: same summary -> same release, no new embeddings.
    again = publish_parsed(store, parse_run_id="p1", embedder=fake_embedder(calls), project="p")
    assert again["release_id"] == manifest["release_id"] and len(calls) == 2


def test_vectors_are_reused_across_releases_and_degraded_runs_are_refused(parsed_run):
    root, summary = parsed_run
    store = ObjectStore(str(root))
    calls = []
    publish_parsed(store, summary_key=summary["summary_key"], embedder=fake_embedder(calls), project="p")
    bad = {**summary, "quality": {**summary["quality"], "status": "degraded"}}
    key = summary["summary_key"].replace("summary.json", "degraded_summary.json")
    store.write_json(key, bad)
    with pytest.raises(ValueError, match="degraded"):
        publish_parsed(store, summary_key=key, embedder=fake_embedder(calls), project="p")


def test_embedding_failures_over_the_limit_block_the_pointer(parsed_run):
    root, _ = parsed_run
    store = ObjectStore(str(root))

    def broken(value, task, project, title):
        raise RuntimeError("vertex down")
    with pytest.raises(ValueError, match="embedding failures"):
        publish_parsed(store, parse_run_id="p1", embedder=broken, project="p")
    assert not store.exists("live/current.json")


def test_a_release_that_halves_the_catalog_is_refused_and_a_report_is_written(parsed_run):
    root, _ = parsed_run
    store = ObjectStore(str(root))
    # Yesterday's live release had 10 jobs; today's would have 2.
    store.write_json("releases/yesterday/manifest.json", {"indexed_job_count": 10})
    store.write_json("live/current.json", {"release_id": "yesterday"}, create_only=False)
    with pytest.raises(ValueError, match="drop from 10 to 2"):
        publish_parsed(store, parse_run_id="p1", embedder=fake_embedder([]), project="p")
    assert store.read_json("live/current.json") == {"release_id": "yesterday"}

    # With 3 jobs yesterday the drop is fine; the report has one readable line.
    store.write_json("releases/yesterday/manifest.json", {"indexed_job_count": 3}, create_only=False)
    store.write_json("runs/prep1/summary.json", {**store.read_json("runs/prep1/summary.json"),
                     "polls": {"core": {"companies": 6, "ok": 5, "not_ok": 1}},
                     "change_counts": {"new": 2, "unchanged": 1},
                     "quality": {"status": "warn", "level": "yellow", "checks": [
                         {"level": "warn", "message": "First run: nothing to compare against"}]}},
                     create_only=False)
    manifest = publish_parsed(store, parse_run_id="p1", embedder=fake_embedder([]), project="p")
    report = store.read_json("runs/prep1/report.json")
    assert report["release_id"] == manifest["release_id"]
    assert report["line"] == ("YELLOW prep1: companies OK 5/6, live jobs 2, new 2, changed 0, closed 0, "
                              "stale 0, parse failures 0 | First run: nothing to compare against")
