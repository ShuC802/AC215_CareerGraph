"""Offline API contract checks. No resume parsing or cloud calls run here."""

import copy
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src" / "api-service"))
import app as api  # noqa: E402
import catalog as catalog_module  # noqa: E402
from careergraph_jobs.storage import ObjectStore  # noqa: E402


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.delenv("RETRIEVAL_DATABASE_URL", raising=False)
    monkeypatch.setattr(api, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(api, "POOL", Mock())
    with TestClient(api.app) as test_client:
        yield test_client


def test_health(client):
    assert client.get("/health").json()["ok"] is True


def test_upload_requires_valid_resume_and_preferences(client):
    assert client.post("/runs", data={"sample_resume": "true"}).status_code == 422
    assert client.post("/runs", data={"sample_resume": "true", "role_families": "DS",
                                      "levels": "invalid"}).status_code == 422
    assert client.post("/runs", data={"role_families": "DS", "levels": "new_grad"},
                       files={"resume_file": ("resume.pdf", b"not a pdf", "application/pdf")}).status_code == 422


def test_sample_request_saves_independent_preferences_and_queues_work(client):
    response = client.post("/runs", data={"sample_resume": "true",
                                           "role_families": ["DS", "MLE"],
                                           "levels": ["intern", "new_grad"]})
    assert response.status_code == 202
    run_id = response.json()["run_id"]
    assert len(run_id) == 32
    folder = api.RUNS / run_id
    assert json.loads((folder / "preferences.json").read_text(encoding="utf-8")) == {
        "role_families": ["DS", "MLE"], "levels": ["intern", "new_grad"]}
    assert (folder / "resume.txt").exists()
    assert client.get(f"/runs/{run_id}").json()["status"] == "queued"
    api.POOL.submit.assert_called_once()


def test_result_changes_from_preliminary_to_complete(client, monkeypatch):
    run_id = "a" * 32
    folder = api.RUNS / run_id
    folder.mkdir(parents=True)
    api.state(folder, "running", "matching")
    api.write_json(folder / "preliminary.json", {"phase": "preliminary", "jobs": []})
    assert client.get(f"/runs/{run_id}/result").json()["phase"] == "preliminary"

    api.write_json(folder / "report.json", {"jobs": []})
    monkeypatch.setattr(api, "view", lambda report, catalog=None: {"phase": "complete", "jobs": report["jobs"]})
    api.state(folder, "complete", "complete")
    assert client.get(f"/runs/{run_id}/result").json() == {"phase": "complete", "jobs": []}
    assert client.get("/runs/not-a-run-id").status_code == 404


@pytest.mark.parametrize("rag", [False, True])
def test_process_runs_stages_in_order_and_saves_result(client, monkeypatch, tmp_path, rag):
    run_id = "b" * 32
    folder = api.RUNS / run_id
    folder.mkdir(parents=True)
    (folder / "resume.txt").write_text("Synthetic resume", encoding="utf-8")
    preferences = {"role_families": ["DS"], "levels": ["new_grad"]}
    api.write_json(folder / "preferences.json", preferences)
    jd_path = tmp_path / "jds.jsonl"
    requirements = [{"id": "R1", "source_quote": "Python"}, {"id": "R3", "source_quote": "SQL"}]
    rate = {"id": "R2", "kind": "capability", "priority": "preferred", "source_quote": "$35/Hr USD"}
    jd_path.write_text(json.dumps({"job_id": "job-1", "snapshot_id": "s1",
                                   "requirements": [requirements[0], rate, requirements[1]]}) + "\n", encoding="utf-8")
    job_path = tmp_path / "jobs.json"
    job_path.write_text("[]", encoding="utf-8")
    catalog = api.Catalog("test-release", job_path, jd_path, tmp_path / "vectors.jsonl")
    retrieval = {"job_ids": ["job-1"], "pool_count": 1, "groups": [], "embedding": {}}
    if rag:
        retrieval["context"] = {"chunks": [{"job_id": "job-1", "text": "Python"}]}
    monkeypatch.setattr(api, "shortlist", lambda profile, selected, **kwargs: retrieval)
    monkeypatch.setattr(api, "preliminary", lambda retrieval, catalog=None: {
        "phase": "preliminary", "candidate_count": 1, "jobs": []})
    monkeypatch.setattr(api, "view", lambda report, catalog=None: {
        "phase": "complete", "jobs": report["jobs"]})
    stages = []

    def fake_command(run_folder, stage, args):
        stages.append(stage)
        if stage == "resume_parsing":
            api.write_json(run_folder / "profile" / "resume_profile.json",
                           {"resume_id": run_id, "evidence": [{"source_text": "Python"}]})
        elif stage == "matching":
            assert ("--context" in args) == rag
            assert args[args.index("--workers") + 1] == "6"                      # was a fixed 2
            if rag:
                context_path = Path(args[args.index("--context") + 1])
                assert json.loads(context_path.read_text(encoding="utf-8")) == retrieval["context"]
            assert json.loads((run_folder / "shortlist.jsonl").read_text(encoding="utf-8"))["requirements"] == requirements
        elif stage == "recommendation":
            api.write_json(run_folder / "report.json", {"jobs": [{"job_id": "job-1"}]})

    monkeypatch.setattr(api, "command", fake_command)
    api.process(folder, "resume.txt", preferences, catalog)

    assert stages == ["resume_parsing", "matching", "recommendation"]
    assert json.loads((folder / "retrieval.json").read_text(encoding="utf-8"))["job_ids"] == ["job-1"]
    assert json.loads((folder / "shortlist.jsonl").read_text(encoding="utf-8"))["job_id"] == "job-1"
    assert client.get(f"/runs/{run_id}").json()["status"] == "complete"
    assert client.get(f"/runs/{run_id}/result").json()["jobs"] == [{"job_id": "job-1"}]


def test_cloud_request_queues_worker_and_persists_pinned_release(client, monkeypatch, tmp_path):
    store = ObjectStore(str(tmp_path / "objects"))
    monkeypatch.setattr(api, "RUN_STORE", store)
    monkeypatch.setattr(api, "load_catalog_release", lambda: api.Catalog(
        "release1", tmp_path / "jobs.json", tmp_path / "jds.jsonl", tmp_path / "vectors.jsonl"))
    monkeypatch.setenv("CAREERGRAPH_WORKER_URL", "https://worker.example")
    monkeypatch.setenv("CAREERGRAPH_TASKS_QUEUE", "projects/test/locations/us-central1/queues/resumes")
    monkeypatch.setenv("CAREERGRAPH_TASKS_SA", "tasks@test.iam.gserviceaccount.com")
    from google.cloud import tasks_v2
    task_client = Mock()
    monkeypatch.setattr(tasks_v2, "CloudTasksClient", lambda: task_client)
    response = client.post("/runs", data={"sample_resume": "true", "role_families": "DS", "levels": "new_grad"})
    assert response.status_code == 202
    run_id = response.json()["run_id"]
    assert store.read_json(f"resume-runs/{run_id}/request.json")["release_id"] == "release1"
    assert client.get(f"/runs/{run_id}").json()["status"] == "queued"
    assert task_client.create_task.call_args.kwargs["task"]["http_request"]["url"].endswith(run_id)
    api.POOL.submit.assert_not_called()


def test_catalog_pins_immutable_release(monkeypatch, tmp_path):
    store = ObjectStore(str(tmp_path / "objects"))
    store.write_json("live/current.json", {"release_id": "one"})
    store.write_json("releases/one/jobs.json", [{"job_id": "a"}])
    store.write_bytes("releases/one/jds.jsonl", b'{"job_id":"a"}\n')
    store.write_bytes("releases/one/vectors.jsonl", b'{"job_id":"a"}\n')
    import hashlib
    store.write_json("releases/one/manifest.json", {
        "release_id": "one", "indexed_job_count": 1,
        "jobs_key": "releases/one/jobs.json", "parses_key": "releases/one/jds.jsonl",
        "vectors_key": "releases/one/vectors.jsonl",
        "artifact_sha256": {
            "jobs": hashlib.sha256(store.read_bytes("releases/one/jobs.json")).hexdigest(),
            "parses": hashlib.sha256(store.read_bytes("releases/one/jds.jsonl")).hexdigest(),
            "vectors": hashlib.sha256(store.read_bytes("releases/one/vectors.jsonl")).hexdigest(),
        }})
    monkeypatch.setattr(catalog_module, "REPO", tmp_path)
    monkeypatch.setenv("CAREERGRAPH_DATA_STORE", str(tmp_path / "objects"))
    pinned = catalog_module.load_catalog_release()
    store.write_json("live/current.json", {"release_id": "two"}, create_only=False)
    assert catalog_module.load_catalog_release("one").jobs == pinned.jobs


def test_saved_run_does_not_replay_between_baseline_and_rag(client, monkeypatch):
    preferences = {"role_families": ["DS"], "levels": ["new_grad"]}
    folder = api.RUNS / ("c" * 32)
    folder.mkdir(parents=True)
    (folder / "resume.txt").write_bytes(b"synthetic")
    api.write_json(folder / "preferences.json", preferences)
    api.write_json(folder / "report.json", {"jobs": [], "recommender_version": "recommender-v0.4+aliases"})
    api.state(folder, "complete", "complete")
    assert api.saved_run(b"synthetic", preferences) is None            # made by older recommender code
    api.write_json(folder / "report.json", {"jobs": [], "recommender_version": f"{api.RECOMMENDER_VERSION}+aliases"})
    assert api.saved_run(b"synthetic", preferences) == folder.name
    rate = {"id": "R2", "kind": "capability", "priority": "preferred", "source_quote": "$35/Hr USD"}
    (folder / "shortlist.jsonl").write_text(json.dumps({"requirements": [rate]}))
    assert api.saved_run(b"synthetic", preferences) is None
    (folder / "shortlist.jsonl").write_text(json.dumps({"requirements": []}))
    monkeypatch.setenv("RETRIEVAL_DATABASE_URL", "postgresql://test")
    assert api.saved_run(b"synthetic", preferences) is None
    api.write_json(folder / "retrieval_mode.json", {"mode": api.retrieval_mode()})
    assert api.saved_run(b"synthetic", preferences) == folder.name
    monkeypatch.delenv("RETRIEVAL_DATABASE_URL")
    assert api.saved_run(b"synthetic", preferences) is None


def test_plan_uses_only_trusted_jobs_within_reach(monkeypatch):
    titles = {"a": "Data Scientist", "b": "Data Analyst", "c": "Data Scientist (US Citizen)",
              "d": "Data Analyst", "e": "Data Engineer"}
    jobs = [{"job_id": job_id, "snapshot_id": "s1", "company": f"Co {job_id}", "title": title, "location": None,
             "source": {"url": "https://example.com"}, "role_family": "DS", "level": "new_grad"}
            for job_id, title in titles.items()]
    jds = {job_id: {"job_id": job_id, "requirements": [{"priority": "required"}]} for job_id in titles}
    jds["d"]["requirements"] = [{"priority": "preferred"}]           # nothing required: the card needs review
    monkeypatch.setattr(api, "catalog_rows", lambda catalog=None: (jobs, jds))
    monkeypatch.setattr(api, "related", lambda jd, catalog=None: None)

    def where(job_id, priority="required"):
        return {"job_id": job_id, "requirement_id": "R1", "priority": priority}

    def gap(name, *jobs):
        return {"name": name, "kind": "skill", "jobs": list(jobs)}

    report = {"resume_id": "r1", "jobs": [{"job_id": job_id, "rank": rank, "action": "apply", "eligibility": "met",
                                           "required_coverage": 0.8, "notes": [], "more_notes": 0}
                                          for rank, job_id in enumerate(titles, 1)],
              # c: nationality in the title, d: forced to review, e: not within reach, x: not in the catalog
              "jobs_within_reach": ["a", "b", "c", "d", "x"],
              "show_on_resume": [{"skill": "tableau", "jobs": [where("d")]},
                                 {"skill": "sql", "jobs": [where("b", "preferred"), where("a", "preferred"),
                                                           where("a"), where("c"), where("e")]}],
              "to_build": [gap("scala", where("a", "preferred")), gap("go", where("b", "preferred")),
                           gap("aws", where("a", "preferred"), where("b", "preferred")), gap("dbt", where("a")),
                           gap("rust", where("e")), gap("airflow", where("b")), gap("spark", where("b"), where("a")),
                           {"name": "Build dashboards", "kind": "capability",
                            "jobs": [where("a"), where("a", "preferred")]}]}
    full = api.plan(report, ["a", "b"], {job["job_id"]: job for job in jobs})
    result = api.plan_preview(full)
    overview = api.view(report)
    assert overview["plan"] == result
    assert overview["practice_skills"] == ["spark", "airflow", "dbt", "aws", "go", "scala", "sql"]
    assert result["within_reach"] == 2
    assert result["show_on_resume"] == [{"label": "sql", "required_in": 1, "jobs": [
        {"job_id": "a", "company": "Co a", "title": "Data Scientist", "priority": "required"},
        {"job_id": "b", "company": "Co b", "title": "Data Analyst", "priority": "preferred"}]}]
    assert [(item["label"], item["kind"], item["required_in"], len(item["jobs"])) for item in result["to_build"]] == [
        ("spark", "skill", 2, 2), ("airflow", "skill", 1, 1), ("dbt", "skill", 1, 1),      # equal counts: skills first
        ("Build dashboards", "capability", 1, 1), ("aws", "skill", 0, 2)]
    assert [job["job_id"] for job in result["to_build"][0]["jobs"]] == ["a", "b"]        # rank order
    # Where the recommender says that showing the item would change a job's action, the job entry says so.
    changed = copy.deepcopy(report)
    changed["jobs"][0]["action"] = "build"
    changed["to_build"][3]["jobs"][0]["if_closed"] = "apply"                             # dbt, job a
    dbt = next(item for item in api.plan(changed, ["a", "b"], {job["job_id"]: job for job in jobs})["to_build"]
               if item["label"] == "dbt")
    assert dbt["jobs"] == [{"job_id": "a", "company": "Co a", "title": "Data Scientist", "priority": "required",
                            "action": "build", "if_closed": "apply"}]
    assert (result["more_show_on_resume"], result["more_to_build"]) == (0, 2)            # go, scala cut

    old = {key: value for key, value in report.items() if key not in {"jobs_within_reach", "to_build"}}
    assert api.view(old)["plan"] == {"within_reach": 0, "show_on_resume": [], "to_build": [],
                                     "more_show_on_resume": 0, "more_to_build": 0}


def test_resume_part_covers_every_checked_job_in_card_order(monkeypatch):
    ids = [f"j{n}" for n in range(1, 10)]                            # nine jobs: one more than the cards show
    jobs = [{"job_id": job_id, "snapshot_id": "s1", "company": f"Co {job_id}", "title": "Data Scientist",
             "location": None, "source": {"url": "https://example.com"}, "role_family": "DS", "level": "new_grad"}
            for job_id in ids]
    jds = {job_id: {"job_id": job_id, "requirements": [{"priority": "required"}]} for job_id in ids}
    jds["j1"]["requirements"] = [{"priority": "preferred"}]          # nothing required: this card goes last
    monkeypatch.setattr(api, "catalog_rows", lambda catalog=None: (jobs, jds))
    monkeypatch.setattr(api, "related", lambda jd, catalog=None: None)
    lines = [{"id": "E1.1", "text": "Built dashboards in Tableau."}, {"id": "P1.1", "text": "Trained a model."}]

    def cite(job_id, quote, ids, priority="required"):
        return {"job_id": job_id, "requirement_id": "R1", "priority": priority, "quote": quote, "evidence_ids": ids}

    report = {"resume_id": "r1", "jobs": [{"job_id": job_id, "rank": rank, "action": "apply", "eligibility": "met",
                                           "required_coverage": 0.8, "notes": [], "more_notes": 0}
                                          for rank, job_id in enumerate(ids, 1)],
              "resume_lines": lines,
              "citations": [cite("j1", "Tableau", ["E1.1"], "preferred"), cite("j9", "ML", ["P1.1"]),
                            cite("j2", "Dashboards", ["E1.1", "P1.1"])]}
    result = api.view(report)
    assert result["showing"] == 8
    resume = result["resume"]
    assert resume["lines"] == lines
    assert [job["job_id"] for job in resume["jobs"]] == ids[1:] + ["j1"]     # card order, not cut to eight
    assert resume["jobs"][0] == {"job_id": "j2", "company": "Co j2", "title": "Data Scientist"}
    assert resume["cites"] == [
        {"job_id": "j2", "quote": "Dashboards", "priority": "required", "lines": ["E1.1", "P1.1"]},
        {"job_id": "j9", "quote": "ML", "priority": "required", "lines": ["P1.1"]},
        {"job_id": "j1", "quote": "Tableau", "priority": "preferred", "lines": ["E1.1"]}]
    # A report saved before these lists existed gives no resume part, so the page shows no tab for it.
    old = {key: value for key, value in report.items() if key not in {"resume_lines", "citations"}}
    assert api.view(old)["resume"] is None


def test_location_warning_flags_every_non_us_baseline_location():
    def warns(location):
        return any(text.startswith("Listed location") for text in api.posting_warnings({"location": location, "title": ""}))

    locations = {job.get("location") for job in json.loads(api.JOBS.read_text(encoding="utf-8"))}
    # Not warned: every US location, empty and "N Locations", "Remote", and Stripe's bare "Dublin" (no country stated).
    assert {location for location in locations if warns(location)} == {
        "Almaty, Kazakhstan", "Asia", "Barcelona", "Belgrade", "Bengaluru, India", "Bengaluru, Karnātaka, India",
        "Bogota / CUN / Colombia; Bogota D.C. / DC / Colombia; Mexico City / CDMX / Mexico; Sao Paulo / SP / Brazil",
        "Bogota, Colombia", "Bordeaux", "Brazil - Sao Paulo", "CZE - Prague", "Canada",
        "Canada - Remote (ON, AB, BC, or NS Only)", "Canadian Head Office", "Cheonan-si, Chungcheongnam-do", "Cyprus",
        "Davalgonių g., Neveronys, Kauno r. sav., Lithuania", "Dubai, United Arab Emirates",
        "Dublin, Ireland; London, England", "France - Paris", "France - Remote",
        "Gdańsk, Pomeranian Voivodeship, Poland; Warszawa, Masovian Voivodeship, Poland", "Gurgaon, India",
        "Gurugram, Haryana, India", "Hyderabad - TS - IN", "India - Hyderabad", "London",
        "London, England, United Kingdom", "London, UK", "MYS - Kuala Lumpur", "Mexico - Mexico City",
        "New Delhi, Delhi, India", "Norway (Oslo)", "PANAMA BUSINESS CENTER", "Paris", "Penang",
        "Petaling Jaya, , Malaysia", "Prague, Czech Republic", "Remote (Ukraine)", "Remote - Singapore",
        "SINGAPORE GENERAL OFFICE", "Sant Cugat del Valles, Barcelona, Spain", "Seoul", "Seoul, Korea",
        "Shenzhen, China", "Singapore", "Singapore - Singapore", "Singapore, , Singapore", "Singapore, Singapore",
        "Singapore-Yishun", "Sofia, Bulgaria - Hybrid", "Spain - Madrid", "Stockholm", "São Paulo", "Toronto",
        "Toronto, Canada", "Trento", "United Kingdom", "United Kingdom - London", "Uppsala, Sweden"}
    assert not warns("Albuquerque, New Mexico")


def _catalog(monkeypatch, companies, requirements=None):
    jobs = [{"job_id": f"j{i}", "snapshot_id": "s1", "company": company, "title": "Data Scientist",
             "location": None, "source": {"url": "https://example.com"}, "role_family": "DS", "level": "new_grad"}
            for i, company in enumerate(companies)]
    jds = {job["job_id"]: {"job_id": job["job_id"],
                           "requirements": requirements or [{"id": "R1", "priority": "required", "section": None}]}
           for job in jobs}
    monkeypatch.setattr(api, "catalog_rows", lambda catalog=None: (jobs, jds))
    monkeypatch.setattr(api, "related", lambda jd, catalog=None: None)
    return {"resume_id": "r1", "jobs_within_reach": [],
            "jobs": [{"job_id": job["job_id"], "rank": rank, "action": "apply", "eligibility": "met",
                      "required_coverage": 0.8, "notes": [], "more_notes": 0} for rank, job in enumerate(jobs, 1)]}


def test_pay_disclosures_are_not_requirements_or_gaps_in_old_reports(monkeypatch):
    disclosures = ["Expected Compensation:", "The anticipated hourly rate for this position is listed below.",
                   "California Hourly Rate:", "$35/Hr USD", "$113,000 — $119,500 USD"]
    real = ["Experience working with time series or unstructured data", "Experience in compensation analysis",
            "Managed a $500,000 budget", "Estimate customers' willingness to pay"]
    requirements = [{"id": f"R{i}", "kind": "capability", "priority": "preferred", "source_quote": quote}
                    for i, quote in enumerate(disclosures + real)]
    requirements.append({"id": "required", "priority": "required", "kind": "skill", "source_quote": "Python"})
    requirements.append({"id": "elig", "priority": "eligibility", "kind": "qualification",
                         "source_quote": "Visa eligibility depends on base salary"})
    assert api.pay_ids({"requirements": requirements}) == {"R0", "R1", "R2", "R3", "R4"}
    report = _catalog(monkeypatch, ["Acme"], requirements)
    report["jobs_within_reach"] = ["j0"]
    report["jobs"][0]["notes"] = [{"cites": ["R3"]}, {"cites": ["R5"]}]
    report["to_build"] = [{"name": r["source_quote"], "kind": r["kind"],
                           "jobs": [{"job_id": "j0", "requirement_id": r["id"], "priority": r["priority"]}]}
                          for r in requirements if r["priority"] == "preferred"]
    result = api.view(report)
    assert result["jobs"][0]["notes"] == [{"cites": ["R5"]}]
    assert sorted(item["label"] for item in result["plan"]["to_build"]) == sorted(real)
    assert result["plan"]["more_to_build"] == 0


def test_job_plan_keeps_its_own_skills_and_ids_beyond_overview_limit(monkeypatch):
    requirements = [{"id": f"R{i}", "kind": "skill", "priority": "required", "skills_any_of": [{"raw": name}]}
                    for i, name in enumerate(["AWS", "Excel", "Git", "Java", "Python", "SQL", "Spark"])]
    report = _catalog(monkeypatch, ["Alpha", "Beta", "Outside"], requirements)
    report["jobs_within_reach"] = ["j0", "j1"]
    report["to_build"] = [{"kind": "skill", "name": req["skills_any_of"][0]["raw"],
                           "jobs": [{"job_id": "j0", "requirement_id": req["id"], "priority": "required"}]}
                          for req in requirements[:6]]
    report["to_build"][0]["jobs"].append({"job_id": "j1", "requirement_id": "R6", "priority": "preferred"})
    report["jobs"][2]["notes"] = [{"type": "reframe", "text": "Describe the scale.", "cites": ["R3", "E1.1"]}]
    result = api.view(report)
    assert result["plan"]["more_to_build"] == 1
    assert result["practice_skills"] == ["AWS", "Excel", "Git", "Java", "Python", "SQL", "Spark"]
    first, second, outside = result["jobs"]
    assert len(first["plan"]["to_build"]) == 6
    assert first["plan"]["to_build"][-1]["label"] == "SQL"
    assert first["plan"]["to_build"][0]["requirement_ids"] == ["R0"]
    assert second["plan"]["to_build"][0]["requirement_ids"] == ["R6"]
    assert second["plan"]["to_build"][0]["required_in"] == 0
    assert outside["plan"]["to_build"] == []
    assert outside["notes"] == report["jobs"][2]["notes"]
    assert "Spark" in outside["listed_skills"]


def test_employer_notices_are_not_candidate_skills(monkeypatch):
    quotes = ["Why Example", "Free lunches", "You must be authorized to work here.",
              "Experience in AI recruiting", "Our use of AI in recruiting: We may use AI tools.",
              "Recording & AI transcription: Candidates cannot record interviews.",
              "What you'll learn more about after you're hired:", "Meet our team on Slack.",
              "Required:", "Experience with SQL", "In-Office Requirement Statement:",
              "We share the base salary range for this position. The position is also eligible for equity."]
    reqs = [{"id": f"R{i}", "kind": "capability", "source_quote": quote,
             "priority": "eligibility" if i in (2, 10, 11) else "required",
             "section": "Overview" if i < 3 else "Qualifications"} for i, quote in enumerate(quotes)]
    assert api.excluded_ids({"requirements": reqs}, "Example") == {
        "R0", "R1", "R4", "R5", "R6", "R7", "R8", "R10", "R11"}
    report = _catalog(monkeypatch, ["Example"], reqs)
    report["jobs_within_reach"] = ["j0"]
    report["to_build"] = [{"kind": "skill", "name": "AI tools",
                           "jobs": [{"job_id": "j0", "priority": "required", "requirement_id": "R4"}]}]
    result = api.view(report)
    assert not result["plan"]["to_build"] and not result["jobs"][0]["plan"]["to_build"]
    assert "AI tools" not in result["practice_skills"]


def test_full_plan_keeps_evidence_beyond_card_preview_and_deduplicates_citations(monkeypatch):
    reqs = [{"id": rid, "priority": "required", "source_quote": "Use SQL and Python."}
            for rid in ("R1", "R2")]
    report = _catalog(monkeypatch, ["Example"], reqs)
    note = {"text": "Show scale.", "type": "reframe", "cites": ["R2", "P1.1"]}
    report["jobs"][0].update(more_notes=1, additional_notes=[note])
    report["resume_lines"] = [{"id": "P1.1", "text": "Queried data."}]
    report["citations"] = [{"job_id": "j0", "requirement_id": r["id"], "quote": r["source_quote"],
                            "priority": r["priority"], "evidence_ids": ["P1.1"]} for r in reqs]
    result = api.view(report)
    assert result["jobs"][0]["additional_notes"] == [{**note, "quotes": ["Use SQL and Python."]}]
    assert "quotes" not in note
    assert len(result["resume"]["cites"]) == 1


def test_overview_practice_includes_postings_beyond_displayed_cards(monkeypatch):
    report = _catalog(monkeypatch, ["Alpha", "Alpha"])
    monkeypatch.setattr(api, "related", lambda jd, catalog=None: {
        "listed": ["SQL"] if jd["job_id"] == "j0" else ["sql", "Python"],
        "often_also": [{"skill": "Git"}]})
    result = api.view(report)
    assert result["showing"] == 1
    assert result["practice_skills"] == ["SQL", "Python"]


def test_older_saved_plan_preserves_each_jobs_priority(client, monkeypatch):
    where = [{"job_id": "a", "priority": "preferred"}, {"job_id": "b", "priority": "required"}]
    plan = {"to_build": [{"label": "SQL", "kind": "skill", "required_in": 1, "jobs": where}]}
    jobs = [{"job_id": key, "title": "Analyst"} for key in ("a", "b", "c")]
    monkeypatch.setattr(api, "read_result", lambda run_id: {"phase": "complete", "plan": plan, "jobs": jobs})
    result = client.get("/runs/" + "a" * 32 + "/result").json()
    first, second, other = result["jobs"]
    assert first["plan"]["to_build"][0]["required_in"] == 0
    assert second["plan"]["to_build"][0]["jobs"] == [where[1]]
    assert other["practice_skills"] == []
    assert result["plan"] == plan


def test_card_quotes_use_only_cited_requirements_without_changing_report(monkeypatch):
    requirements = [{"id": key, "priority": "required", "source_quote": quote}
                    for key, quote in [("R1", "Explain findings to clients."), ("R2", "SQL"),
                                       ("R3", "Explain findings to clients.")]]
    report = _catalog(monkeypatch, ["Example"], requirements)
    note = {"type": "reframe", "text": "Explain findings…", "cites": ["R3", "E1.2", "R1"]}
    report["jobs"][0]["notes"] = [note]
    card = api.view(report)["jobs"][0]
    assert card["notes"][0]["quotes"] == ["Explain findings to clients."]
    assert "quotes" not in note


def test_top_cards_show_one_posting_per_company(monkeypatch):
    companies = ["CapTech", "Captech ", "Stripe", "CAPTECH", "Lyft", "Stripe", "Braze", "Hive", "Ramp", "Plaid",
                 "Notion", "Figma", "Rippling"]
    out = api.view(_catalog(monkeypatch, companies))
    assert [card["company"] for card in out["jobs"]] == ["CapTech", "Stripe", "Lyft", "Braze", "Hive", "Ramp",
                                                         "Plaid", "Notion"]
    assert out["showing"] == 8 and out["total_matched"] == len(companies)
    retrieval = {"job_ids": [f"j{i}" for i in range(len(companies))], "pool_count": 40}
    assert [card["company"] for card in api.preliminary(retrieval)["jobs"]][:3] == ["CapTech", "Stripe", "Lyft"]


def test_a_posting_with_only_duties_is_assessed_with_a_warning(monkeypatch):
    duties = [{"id": "R1", "priority": "preferred", "section": "What you'll do"}]
    card = api.view(_catalog(monkeypatch, ["Co"], duties))["jobs"][0]
    assert card["action"] == "apply" and card["required_coverage"] == 0.8
    assert "no explicit requirements" in card["quality_warning"]
    nothing = [{"id": "R1", "priority": "preferred", "section": "Nice to have"}]
    card = api.view(_catalog(monkeypatch, ["Co"], nothing))["jobs"][0]
    assert card["action"] == "needs_review" and card["required_coverage"] is None


def test_plan_and_resume_distinguish_duties_from_preferred_skills(monkeypatch):
    requirements = [{"id": "R1", "priority": "preferred", "section": "Responsibilities"},
                    {"id": "R2", "priority": "preferred", "section": "Nice to have"}]
    report = _catalog(monkeypatch, ["Co"], requirements)
    entries = [{"job_id": "j0", "requirement_id": req["id"], "priority": "preferred"} for req in requirements]
    report.update(jobs_within_reach=["j0"],
                  show_on_resume=[{"skill": name, "jobs": [entry]} for name, entry in zip(["SQL", "Excel"], entries)],
                  resume_lines=[{"id": "E1.1", "text": "Used SQL and Excel."}],
                  citations=[{**e, "quote": "Use SQL or Excel", "evidence_ids": ["E1.1"]} for e in entries])
    result = api.view(report)
    assert {item["label"]: item["jobs"][0]["priority"] for item in result["plan"]["show_on_resume"]} == {
        "SQL": "duty", "Excel": "preferred"}
    assert [c["priority"] for c in result["resume"]["cites"]] == ["duty", "preferred"]


def test_match_workers_come_from_the_environment(monkeypatch):
    monkeypatch.delenv("CAREERGRAPH_MATCH_WORKERS", raising=False)
    assert api.match_workers() == 6
    monkeypatch.setenv("CAREERGRAPH_MATCH_WORKERS", "9")
    assert api.match_workers() == 9
    monkeypatch.setenv("CAREERGRAPH_MATCH_WORKERS", "0")
    assert api.match_workers() == 1          # never zero workers


def test_postings_with_stated_requirements_come_before_duty_only_ones(monkeypatch):
    """Seen live: a posting with no requirements, scored 92% on its duties, was the first card."""
    jobs = [{"job_id": job_id, "snapshot_id": "s1", "company": company, "title": "Data Scientist",
             "location": None, "source": {"url": "https://example.com"}, "role_family": "DS", "level": "new_grad"}
            for job_id, company in [("duty", "Koah"), ("req", "Triumph")]]
    jds = {"duty": {"job_id": "duty", "requirements": [{"id": "R1", "priority": "preferred", "section": "What you'll do"}]},
           "req": {"job_id": "req", "requirements": [{"id": "R1", "priority": "required", "section": None}]}}
    monkeypatch.setattr(api, "catalog_rows", lambda catalog=None: (jobs, jds))
    monkeypatch.setattr(api, "related", lambda jd, catalog=None: None)
    report = {"resume_id": "r1", "jobs_within_reach": [], "jobs": [
        {"job_id": "duty", "rank": 1, "action": "apply", "eligibility": "met", "required_coverage": 0.92,
         "notes": [], "more_notes": 0},
        {"job_id": "req", "rank": 2, "action": "apply", "eligibility": "met", "required_coverage": 0.71,
         "notes": [], "more_notes": 0}]}
    cards = api.view(report)["jobs"]
    assert [card["company"] for card in cards] == ["Triumph", "Koah"]
    assert cards[1]["action"] == "apply"                      # same advice, lower place
