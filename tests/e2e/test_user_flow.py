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
