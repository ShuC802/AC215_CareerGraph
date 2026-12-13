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


def test_interview_offline_keeps_the_draft_and_waits_for_a_debrief(home: Page):
    if home.request.get(API_URL + "/health").json().get("mode") != "offline":
        pytest.skip("avoid sending test answers to the live model")
    choose_sample_and_preferences(home, ["Data Scientist", "Data Analyst"], ["Internship", "New grad (0–2 years)"])
    home.get_by_role("button", name="View matches").click()
    tab = home.get_by_role("tab", name="Learn & practice")
    tab.click(timeout=MATCH_TIMEOUT_MS)
    home.get_by_role("button", name="Mock interview").click()
    home.get_by_role("button", name="Start interview").click()
    expect(home.locator(".question").last).to_be_visible()
    expect(home.get_by_role("button", name="Hint")).to_be_hidden()
    answer = home.get_by_role("textbox", name="Message")
    send = home.get_by_role("button", name="Send")
    expect(send).to_be_disabled()
    answer.fill("I cleaned the data.")
    home.get_by_role("tab", name="Jobs").click()
    tab.click()
    expect(answer).to_have_value("I cleaned the data.")
    # A failed request must not lose the draft or count as an answer.
    home.route("**/practice", lambda route: route.fulfill(status=503), times=1)
    send.click()
    expect(home.get_by_role("alert")).to_be_visible()
    expect(answer).to_have_value("I cleaned the data.")
    send.click()
    expect(home.locator(".conversation")).to_contain_text("I cleaned the data.")
    expect(answer).to_have_value("")
    with home.expect_request("**/practice") as sent:
        home.get_by_role("button", name="End interview").click()
    body = sent.value.post_data_json
    assert body["finish"] and len(body["history"]) == 1
    assert body["history"][0]["answer"] == "I cleaned the data."
    expect(answer).to_be_hidden()
    home.get_by_role("button", name="Practice again").click()
    expect(home.get_by_role("button", name="Start interview")).to_be_visible()


def open_sample_result(home: Page, jobs: list[dict], plan: dict, skills: list[str], resume: dict | None = None):
    run = {"run_id": "a" * 32, "status": "complete"}
    result = {"phase": "complete", "showing": len(jobs), "total_matched": len(jobs), "jobs": jobs,
              "plan": plan, "practice_skills": skills, "resume": resume}
    home.route("**/runs", lambda route: route.fulfill(json=run))
    home.route("**/runs/" + run["run_id"], lambda route: route.fulfill(json=run))
    home.route("**/result", lambda route: route.fulfill(json=result))
    choose_sample_and_preferences(home, ["Data Scientist"], ["Internship"])
    home.get_by_role("button", name="View matches").click()


def test_guided_practice_for_all_jobs_includes_skills_beyond_the_plan(home: Page):
    jobs = [{"job_id": "a", "title": "Analyst", "company": "Acme", "action": "build", "notes": []}]
    skills = ["PyTorch", "TensorFlow", "XGBoost", "LightGBM", "visualization", "SQL", "Git"]
    items = [{"label": skill, "kind": "skill", "required_in": 1, "jobs": jobs} for skill in skills[:5]]
    open_sample_result(home, jobs, {"within_reach": 1, "to_build": items, "show_on_resume": []}, skills)
    home.route("**/practice", lambda route: route.fulfill(json={"question": "How do you create a branch?"}))
    home.get_by_role("tab", name="Learn & practice").click()
    skill = home.get_by_role("combobox", name="Skill")
    expect(skill.locator('optgroup[label="From your plan"] option')).to_have_text(skills[:5])
    expect(skill.locator('optgroup[label="More skills from your matches"] option')).to_have_text(["Git", "SQL"])
    skill.select_option(value="Git")
    with home.expect_request("**/practice") as sent:
        home.get_by_role("button", name="Start practice").click()
    body = sent.value.post_data_json
    assert body["mode"] == "learn" and body["topic"] == "Git"
    assert "job_id" not in body


def test_guided_practice_keeps_teaching_until_the_learner_wraps_up(home: Page):
    jobs = [{"job_id": "a", "title": "Analyst", "company": "Acme", "action": "build", "notes": []}]
    open_sample_result(home, jobs, {"within_reach": 1, "to_build": [], "show_on_resume": []}, ["Git"])
    turns = []

    def teach(route):
        request = route.request.post_data_json
        turns.append(request)
        if request.get("finish"):
            route.fulfill(json={"question": "", "feedback": "You practiced branch creation."})
        else:
            route.fulfill(json={"feedback": f"Example {len(turns)}", "question": f"Try step {len(turns)}?"})

    home.route("**/practice", teach)
    home.get_by_role("tab", name="Learn & practice").click()
    home.get_by_role("button", name="Start practice").click()
    conversation = home.locator(".conversation")
    expect(conversation).to_contain_text("Try step 1?")
    answer = home.get_by_role("textbox", name="Message")
    messages = [("Send", "idk"), ("Hint", "Give me a hint."), ("Example", "Show me an example."),
                ("Send", "git switch -c clean-data")] + [("Send", f"My follow-up {i}") for i in range(7)]
    for i, (button, message) in enumerate(messages, 1):
        if button == "Send":
            answer.fill(message)
        home.get_by_role("button", name=button).click()
        expect(conversation).to_contain_text(f"Try step {i + 1}?")
        assert turns[-1]["history"][-1] == {"question": f"Try step {i}?", "feedback": f"Example {i}", "answer": message}
    # The visible conversation still includes the first exchange after it falls out of the model context.
    expect(conversation).to_contain_text("idk")
    assert [turn["answer"] for turn in turns[-1]["history"]] == [message for _, message in messages[-10:]]
    expect(conversation).not_to_contain_text(re.compile(r"Question \d+ of \d+"))
    expect(answer).to_be_enabled()
    home.get_by_role("button", name="Wrap up").click()
    expect(home.get_by_text("You practiced branch creation.")).to_be_visible()
    assert turns[-1]["finish"] and turns[-1]["history"] == turns[-2]["history"]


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
             "practice_skills": [skill], "notes": [{"type": "reframe", "task": task, "text": note, "cites": ["R1", line]}]}
            for company, action, skill, task, note, line in [
                ("Acme", "apply", "SQL", "Show query volume", "Describe the query volume.", "P1.1"),
                ("Beta", "reframe", "Python", "Show model selection", "Explain the model choice.", "P2.1")]]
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
    expect(panel).to_contain_text("Show query volume")
    expect(panel).to_contain_text("Show model selection")
    home.get_by_role("tab", name="Jobs").click()
    cards.first.get_by_role("button", name="View plan").click()
    expect(home.get_by_role("tab", name="Plan")).to_have_attribute("aria-selected", "true")
    for view in ("Plan", "Your resume"):
        home.get_by_role("tab", name=view).click()
        expect(panel.get_by_text("Show query volume")).to_be_visible()
        expect(panel).not_to_contain_text("Show model selection")
        evidence = panel.get_by_text("Describe the query volume.")
        expect(evidence).to_be_hidden()
        expect(panel.get_by_text("Wrote queries.")).to_be_hidden()
        panel.get_by_text("Details", exact=True).click()
        expect(evidence).to_be_visible()
    expect(panel.get_by_text("Wrote queries.")).to_be_visible()
    expect(panel).not_to_contain_text("Fit a classifier")
    practice.click()
    home.get_by_role("button", name="Guided practice").click()
    expect(skill.locator("option")).to_have_text(["SQL"])
    expect(role).to_be_hidden()
    with home.expect_request("**/practice") as sent:
        home.get_by_role("button", name="Start practice").click()
    assert {"finish": False, **sent.value.post_data_json} == {
        "mode": "learn", "topic": "SQL", "job_id": "Acme", "history": [], "finish": False}
    home.get_by_role("textbox", name="Message").fill("Acme draft")
    home.get_by_role("tab", name="Jobs").click()
    cards.last.get_by_text("Analyst", exact=True).click()
    expect(panel).to_contain_text("Show model selection")
    expect(panel).not_to_contain_text("Show query volume")
    practice.click()
    expect(home.get_by_role("textbox", name="Message")).to_be_hidden()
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
        home.get_by_role("button", name="Start interview").click()
    assert {"finish": False, **sent.value.post_data_json} == {
        "mode": "interview", "topic": "Analyst", "job_id": "Beta", "history": [], "finish": False}
