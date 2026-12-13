"""System (end-to-end) tests: a real browser drives the running app through the frontend.

Start the app first (`docker compose up`, offline demo mode by default), then:
    uv run --project tests/e2e pytest tests/e2e
CAREERGRAPH_URL selects the frontend (default http://127.0.0.1:8080, the Compose frontend).
"""

import os
import re

import pytest
from playwright.sync_api import Page, expect

BASE_URL = os.environ.get("CAREERGRAPH_URL", "http://127.0.0.1:8080").rstrip("/")
# Behind nginx (Docker Compose) the API is under /api; the Node dev server on :5173 calls :8000 directly.
API_URL = os.environ.get("CAREERGRAPH_API_URL",
                         "http://127.0.0.1:8000" if BASE_URL.endswith(":5173") else BASE_URL + "/api")
MATCH_TIMEOUT_MS = 120_000


@pytest.fixture
def home(page: Page) -> Page:
    page.goto(BASE_URL)
    expect(page.get_by_role("heading", name="Upload your resume")).to_be_visible()
    return page


def choose_sample_and_preferences(page: Page, roles: list[str], levels: list[str]) -> None:
    page.get_by_role("button", name="Use a sample resume").click()
    expect(page.locator(".filename")).to_have_text("Sample resume")
    page.get_by_role("button", name="Continue").click()
    expect(page.get_by_role("heading", name="Choose your preferences")).to_be_visible()
    for name in roles + levels:
        page.get_by_label(name).check()


def test_continue_needs_a_resume(home: Page):
    expect(home.get_by_role("button", name="Continue")).to_be_disabled()
    home.get_by_role("button", name="Use a sample resume").click()
    expect(home.get_by_role("button", name="Continue")).to_be_enabled()


def test_offline_demo_mode_is_explained(home: Page):
    if home.request.get(API_URL + "/health").json().get("mode") != "offline":
        pytest.skip("the app is running with cloud credentials")
    expect(home.get_by_role("note")).to_contain_text("Offline demo mode")
    expect(home.locator("input[type=file]")).to_be_disabled()


def test_view_matches_needs_a_role_and_a_level(home: Page):
    choose_sample_and_preferences(home, roles=["Data Scientist"], levels=[])
    expect(home.get_by_role("button", name="View matches")).to_be_disabled()
    home.get_by_label("New grad (0–2 years)").check()
    expect(home.get_by_role("button", name="View matches")).to_be_enabled()


def test_sample_resume_gets_recommendation_cards(home: Page):
    choose_sample_and_preferences(home, roles=["Data Scientist", "Data Analyst"],
                                  levels=["Internship", "New grad (0–2 years)"])
    home.get_by_role("button", name="View matches").click()
    expect(home.get_by_role("heading", name="Matches")).to_be_visible()
    cards = home.locator("article.job-card")
    expect(cards.first).to_be_visible(timeout=MATCH_TIMEOUT_MS)
    expect(home.locator(".result-count")).to_have_text(re.compile(r"\d+ jobs checked · Showing \d+"),
                                                        timeout=MATCH_TIMEOUT_MS)
    assert 1 <= cards.count() <= 8
    first = cards.first
    expect(first.locator(".badge")).to_have_text(re.compile("Apply|Reframe|Build|Needs review"))
    expect(first.get_by_role("link", name=re.compile("View original job"))).to_have_attribute(
        "href", re.compile("^https?://"))
    # The plan across jobs (or its empty state) is on its own tab, which opens once matching is complete.
    plan = home.get_by_role("region", name="Your plan across jobs")
    expect(plan).to_be_hidden()
    home.get_by_role("tab", name="Plan").click(timeout=MATCH_TIMEOUT_MS)
    expect(plan).to_contain_text("within reach")
    expect(cards.first).to_be_hidden()
    # The resume tab says which resume lines the matcher cites, or that it cited none (offline mode).
    home.get_by_role("tab", name="Your resume").click()
    expect(home.get_by_role("region", name="Your resume, line by line")).to_contain_text(
        re.compile("Cited in|cited none of your resume lines"))
    expect(plan).to_be_hidden()


def test_back_keeps_the_selected_preferences(home: Page):
    choose_sample_and_preferences(home, roles=["Data Engineer"], levels=["Campus hire"])
    home.get_by_role("button", name="View matches").click()
    home.get_by_role("button", name="← Back to preferences").click()
    expect(home.get_by_label("Data Engineer")).to_be_checked()
    expect(home.get_by_label("Campus hire")).to_be_checked()


def test_practice_round_offline(home: Page):
    if home.request.get(API_URL + "/health").json().get("mode") != "offline":
        pytest.skip("avoid sending test answers to the live model")
    choose_sample_and_preferences(home, ["Data Scientist", "Data Analyst"], ["Internship", "New grad (0–2 years)"])
    home.get_by_role("button", name="View matches").click()
    tab = home.get_by_role("tab", name="Learn & practice")
    tab.click(timeout=MATCH_TIMEOUT_MS)
    home.get_by_role("button", name="Mock interview").click()
    home.get_by_role("button", name="Start practice").click()
    expect(home.locator(".question")).to_contain_text("project")
    answer = home.get_by_role("textbox", name="Your answer")
    expect(home.get_by_role("button", name="Next question")).to_be_disabled()
    answer.fill("I cleaned the data.")
    home.get_by_role("tab", name="Jobs").click()
    tab.click()
    expect(answer).to_have_value("I cleaned the data.")
    # A failed request must not lose the draft or count as an answer.
    home.route("**/practice", lambda route: route.fulfill(status=503), times=1)
    home.get_by_role("button", name="Next question").click()
    expect(home.get_by_role("alert")).to_be_visible()
    expect(answer).to_have_value("I cleaned the data.")
    home.get_by_role("button", name="Next question").click()
    expect(home.locator(".session-step")).to_contain_text("Question 2 of 3")
    answer.fill("I compared two methods.")
    home.get_by_role("button", name="Next question").click()
    expect(home.locator(".session-step")).to_contain_text("Question 3 of 3")
    answer.fill("I checked the counts.")
    home.get_by_role("button", name="Finish practice").click()
    expect(home.locator(".session-step")).to_contain_text("Complete")
    expect(home.get_by_role("heading", name="Try it yourself")).to_be_visible()
    home.get_by_text("Review your answers", exact=True).click()
    expect(home.locator(".past-answer")).to_have_count(3)
    home.get_by_role("button", name="Practice again").click()
    expect(home.get_by_role("button", name="Start practice")).to_be_visible()


def open_sample_result(home: Page, jobs: list[dict], plan: dict, skills: list[str], resume: dict | None = None):
    run = {"run_id": "a" * 32, "status": "complete"}
    result = {"phase": "complete", "showing": len(jobs), "total_matched": len(jobs), "jobs": jobs,
              "plan": plan, "practice_skills": skills, "resume": resume}
    home.route("**/runs", lambda route: route.fulfill(json=run))
    home.route("**/runs/" + run["run_id"], lambda route: route.fulfill(json=run))
    home.route("**/result", lambda route: route.fulfill(json=result))
    choose_sample_and_preferences(home, ["Data Scientist"], ["Internship"])
    home.get_by_role("button", name="View matches").click()


def test_filter_plan_and_practice_link(home: Page):
    # Fixed cards let us exercise mixed priorities and a nonempty plan even with the offline matcher.
    jobs = [{"job_id": str(i), "title": title, "action": action, "company": "Example", "notes": []}
            for i, (title, action) in enumerate([("Analyst", "apply"), ("Engineer", "build")])]
    item = {"label": "SQL", "kind": "skill", "required_in": 1, "jobs": [
        {**jobs[0], "priority": "required"}, {**jobs[1], "priority": "preferred"}]}
    plan = {"within_reach": 2, "to_build": [item], "show_on_resume": []}
    open_sample_result(home, jobs, plan, ["SQL"])
    home.get_by_role("button", name="Build 1").click()
    expect(home.locator("article.job-card")).to_have_count(1)
    expect(home.locator("article.job-card")).to_contain_text("Engineer")
    home.get_by_role("tab", name="Jobs").press("ArrowRight")
    home.get_by_role("checkbox", name="SQL · required in 1, nice to have in 1").check()
    home.get_by_role("button", name="Practice SQL").click()
    expect(home.get_by_role("combobox", name="Skill")).to_have_value("SQL")
    home.get_by_role("tab", name="Plan").click()
    expect(home.get_by_role("checkbox")).to_be_checked()
    home.get_by_role("tab", name="Jobs").click()
    expect(home.get_by_role("button", name="Build 1")).to_have_attribute("aria-pressed", "true")


def test_job_focus_carries_over_to_plan_resume_and_practice(home: Page):
    # The two postings share a title. The first has a partial match but no supported citation.
    plan = {"within_reach": 1, "to_build": [], "show_on_resume": []}
    jobs = [{"job_id": company, "title": "Analyst", "company": company, "action": action, "plan": plan,
             "practice_skills": [skill], "notes": [{"type": "reframe", "text": note, "cites": ["R1", line]}]}
            for company, action, skill, note, line in [
                ("Acme", "apply", "SQL", "Describe the query volume.", "P1.1"),
                ("Beta", "reframe", "Python", "Explain the model choice.", "P2.1")]]
    resume = {"jobs": jobs, "lines": [{"id": "P1.1", "text": "Wrote queries."}, {"id": "P2.1", "text": "Trained a model."}],
              "cites": [{"job_id": "Beta", "quote": "Fit a classifier", "priority": "required", "lines": ["P2.1"]}]}
    open_sample_result(home, jobs, {**plan, "within_reach": 2}, ["SQL", "Python"], resume)
    home.route("**/practice", lambda route: route.fulfill(json={"question": "What would you test?", "offline": True}))
    panel = home.get_by_role("tabpanel")
    cards = home.locator("article.job-card")
    practice = home.get_by_role("tab", name="Learn & practice")
    skill = home.get_by_role("combobox", name="Skill")
    role = home.get_by_role("combobox", name="Role")
    home.get_by_role("tab", name="Plan").click()
    expect(panel).to_contain_text("Describe the query volume.")
    expect(panel).to_contain_text("Explain the model choice.")
    home.get_by_role("tab", name="Jobs").click()
    cards.first.get_by_role("button", name="View plan").click()
    expect(home.get_by_role("tab", name="Plan")).to_have_attribute("aria-selected", "true")
    expect(panel).to_contain_text("Describe the query volume.")
    expect(panel).not_to_contain_text("Explain the model choice.")
    home.get_by_role("tab", name="Your resume").click()
    expect(panel).to_contain_text("Describe the query volume.")
    expect(panel).to_contain_text("Wrote queries.")
    expect(panel).not_to_contain_text("Fit a classifier")
    practice.click()
    home.get_by_role("button", name="Guided practice").click()
    expect(skill.locator("option")).to_have_text(["SQL"])
    expect(role).to_be_hidden()
    with home.expect_request("**/practice") as sent:
        home.get_by_role("button", name="Start practice").click()
    assert sent.value.post_data_json == {"mode": "learn", "topic": "SQL", "job_id": "Acme", "history": []}
    home.get_by_role("textbox", name="Your answer").fill("Acme draft")
    home.get_by_role("tab", name="Jobs").click()
    cards.last.get_by_text("Analyst", exact=True).click()
    expect(panel).to_contain_text("Explain the model choice.")
    expect(panel).not_to_contain_text("Describe the query volume.")
    practice.click()
    expect(home.get_by_role("textbox", name="Your answer")).to_be_hidden()
    home.get_by_role("button", name="Guided practice").click()
    expect(skill.locator("option")).to_have_text(["Python"])
    home.get_by_role("button", name="Mock interview").click()
    expect(skill).to_be_hidden()
    expect(role.locator("option")).to_have_text([re.compile("Beta")])
    home.get_by_role("button", name="All jobs").click()
    home.get_by_role("button", name="Mock interview").click()
    expect(role.locator("option")).to_have_text([re.compile("Acme"), re.compile("Beta")])
    role.select_option(value="Beta")
    with home.expect_request("**/practice") as sent:
        home.get_by_role("button", name="Start practice").click()
    assert sent.value.post_data_json == {"mode": "interview", "topic": "Analyst", "job_id": "Beta", "history": []}
