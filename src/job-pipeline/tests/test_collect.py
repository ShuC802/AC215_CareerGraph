"""collect: quick filter, JD fetch only for kept jobs, per-company status, fingerprints."""

from __future__ import annotations

from datetime import date

import pytest

from careergraph_jobs import collect as C
from careergraph_jobs.storage import ObjectStore

JD = "Responsibilities\n- Build dashboards in SQL and Python for the product team.\n" * 8   # > 300 characters


def gh(id, title, location, content=JD, posted="2026-11-01"):
    return {"id": id, "title": title, "location": {"name": location}, "absolute_url": f"https://x/{id}",
            "first_published": posted, "content": content}


@pytest.fixture
def fake_web(monkeypatch):
    calls = []
    pages = {
        "https://boards-api.greenhouse.io/v1/boards/acme/jobs?content=true": {"jobs": [
            gh(1, "Data Scientist, New Grad", "New York, NY"),
            gh(2, "Senior Data Scientist", "New York, NY"),            # senior
            gh(3, "Data Scientist II", "London, UK"),                  # not US
            gh(4, "Software Engineer", "Austin, TX"),                  # not our role
            gh(5, "Data Analyst", "Remote"),                           # location unknown -> dropped
            gh(6, "Data Analyst", "Chicago, IL", posted="2024-01-01"), # older than a year
            gh(7, "Data Engineer", "Seattle, WA", content="Too short"),
            gh(8, "Data Scientist, New Grad", "Boston, MA"),           # same JD as job 1 -> duplicate
            gh(9, "Data Scientist III", "Boston, MA"),                 # level number
        ]},
        "https://boards-api.greenhouse.io/v1/boards/empty/jobs?content=true": {"jobs": []},
        "https://api.smartrecruiters.com/v1/companies/smart/postings": {"totalFound": 2, "content": [
            {"id": "a", "name": "Machine Learning Engineer", "location": {"city": "Austin", "country": "us"},
             "releasedDate": "2026-12-01"},
            {"id": "b", "name": "Recruiter", "location": {"city": "Austin", "country": "us"}},
        ]},
        "https://api.smartrecruiters.com/v1/companies/smart/postings/a": {
            "jobAd": {"sections": {"q": {"title": "Qualifications", "text": "<ul><li>PyTorch</li></ul>" + JD}}}},
    }

    def fake_fetch(method, url, **kw):
        calls.append(url)
        if url not in pages:
            raise RuntimeError("HTTP 404")
        return pages[url]

    monkeypatch.setattr(C, "fetch", fake_fetch)
    return calls


COMPANIES = [{"name": "Acme", "provider": "greenhouse", "token": "acme"},
             {"name": "Empty", "provider": "greenhouse", "token": "empty"},
             {"name": "Gone", "provider": "greenhouse", "token": "gone"},
             {"name": "Smart", "provider": "smartrecruiters", "token": "smart"}]


def test_collect_filters_fetches_and_records_status(tmp_path, fake_web):
    store = ObjectStore(str(tmp_path))
    summary = C.collect(store, "run_2026-12-11", companies=COMPANIES, workers=2)
    rows = [r for r in __import__("careergraph_jobs.storage", fromlist=["read_jsonl"]).read_jsonl(
        store.read_bytes(summary["jobs_key"]))]
    assert sorted((r["company"], r["title"]) for r in rows) == [
        ("Acme", "Data Scientist, New Grad"), ("Smart", "Machine Learning Engineer")]
    assert summary["funnel"]["duplicate"] == 1 and summary["funnel"]["jd_too_short"] == 1
    status = {s["code"]: s["status"] for s in store.read_json(summary["companies_key"])}
    assert status == {"greenhouse:acme": "ok", "greenhouse:empty": "empty", "greenhouse:gone": "failed",
                      "smartrecruiters:smart": "ok"}
    # The JD request is made only for the SmartRecruiters job that passed the title filter.
    assert [u for u in fake_web if u.endswith("/postings/b")] == []
    smart = next(r for r in rows if r["provider"] == "smartrecruiters")
    assert smart["role_family"] == "MLE" and "- PyTorch" in smart["description_text"]
    # A retried task reads the finished result instead of polling again.
    before = len(fake_web)
    assert C.collect(store, "run_2026-12-11", companies=COMPANIES) == summary
    assert len(fake_web) == before


def test_fingerprint_ignores_formatting_but_not_content():
    base = C.jd_hash("Data Analyst", "Requirements\n- SQL – 2 years\n- Python")
    assert C.jd_hash("data analyst", "Requirements\n•  SQL — 2 years\n\nPython ") == base
    assert C.jd_hash("Data Analyst", "Requirements\n- SQL – 3 years\n- Python") != base


def test_job_id_uses_company_code_not_name():
    a = {"name": "Pfizer", "provider": "workday", "host": "pfizer.wd1.myworkdayjobs.com", "tenant": "pfizer",
         "site": "PfizerCareers"}
    assert C.job_id(a, "/job/1") == C.job_id({**a, "name": "Pfizer Inc."}, "/job/1")
    assert C.company_code(a) == "workday:pfizer.wd1.myworkdayjobs.com/pfizer/PfizerCareers"


@pytest.mark.parametrize("title,role", [
    ("Data Scientist", "DS"), ("Machine Learning Engineer, New Grad", "MLE"), ("Data Engineer I", "DE"),
    ("Data & Analytics Intern", "DA"), ("Machine Learning Intern", "MLE"),
    ("Research Scientist Intern, Machine Learning", None), ("Product Manager", None)])
def test_role_of(title, role):
    assert C.role_of(title) == role


@pytest.mark.parametrize("locations,country,expected", [
    (["New York, NY"], None, True), (["Toronto, ON"], None, False), (["Remote"], None, None),
    (["London, UK", "Austin, TX"], None, True), (["Dublin, CA"], None, True), (["Paris"], "us", True)])
def test_job_in_us(locations, country, expected):
    assert C.job_in_us({"locations": locations, "country": country}) is expected


def test_run_id_must_carry_a_date():
    assert C.run_date("run_2026-12-11") == date(2026, 12, 11)
    with pytest.raises(ValueError):
        C.run_date("run_tracker-2026-11-06")


def test_rate_limited_workday_company_is_retried_once_after_a_pause(tmp_path, monkeypatch):
    company = {"name": "Big", "provider": "workday", "host": "big.wd5.myworkdayjobs.com", "tenant": "big",
               "site": "Careers"}
    tries = []

    def listing(c):
        tries.append(1)
        if len(tries) == 1:
            raise RuntimeError("HTTP 429")
        return [C._job("/job/1", "Data Analyst", ["Austin, TX"], "https://x/1", path="/job/1")], []

    def detail(c, j):
        j["jd"] = JD

    monkeypatch.setitem(C.LIST, "workday", listing)
    monkeypatch.setitem(C.JD, "workday", detail)
    monkeypatch.setattr(C, "RETRY_COOL_DOWN", 0)
    summary = C.collect(ObjectStore(str(tmp_path)), "run_2026-12-11", companies=[company], providers="workday")
    assert len(tries) == 2 and summary["jobs"] == 1
    assert summary["workday_retried"] == 1 and summary["workday_retry_ok"] == 1


def test_workday_is_off_unless_enabled(monkeypatch):
    monkeypatch.delenv("CAREERGRAPH_PROVIDERS", raising=False)
    assert "workday" not in C.enabled_providers()
    monkeypatch.setenv("CAREERGRAPH_PROVIDERS", "greenhouse,workday")
    assert C.enabled_providers() == ("greenhouse", "workday")
    with pytest.raises(ValueError):
        C.enabled_providers("greenhouse,taleo")


def test_disabled_providers_are_not_polled(tmp_path, fake_web):
    wd = {"name": "Big", "provider": "workday", "host": "big.wd5.myworkdayjobs.com", "tenant": "big", "site": "C"}
    summary = C.collect(ObjectStore(str(tmp_path)), "run_2026-12-11", companies=COMPANIES + [wd])
    assert summary["companies_skipped"] == 1 and summary["companies"] == 4
    assert not any("myworkdayjobs" in u for u in fake_web)
