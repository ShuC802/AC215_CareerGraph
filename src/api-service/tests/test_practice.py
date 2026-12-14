"""Practice turns use a completed match and never need a real model in tests."""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app as api  # noqa: E402
import llm_client  # noqa: E402

client = TestClient(api.app)
URL = "/runs/" + "a" * 32 + "/practice"
START = {"mode": "learn", "topic": "SQL", "history": []}
TURN = {"question": "How would you keep one row per customer?", "answer": "Group by customer ID."}


@pytest.fixture
def model(monkeypatch):
    result = {"phase": "complete", "plan": {"to_build": [{"kind": "skill", "label": "SQL"}], "show_on_resume": []},
              "jobs": [{"job_id": "job-a", "title": "Data Analyst", "listed_skills": ["Python"]},
                       {"job_id": "job-b", "title": "Data Engineer", "listed_skills": ["Spark"]}],
              "resume": {"lines": [{"text": "PRIVATE RESUME LINE"}]}}
    monkeypatch.setattr(api, "read_result", lambda run_id: result)
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    factory = MagicMock()
    monkeypatch.setattr(llm_client, "chat_client", factory)
    return factory


def test_practice_skills_prioritize_named_plan_skills_and_skip_sentences():
    plan = {"to_build": [{"kind": "skill", "label": "SQL"}, {"kind": "capability", "label": "Build dashboards"}],
            "show_on_resume": [{"label": "Git"}, {"label": "SQL"}, {"kind": "capability", "label": "Lead teams"}]}
    jobs = [{"title": "Data Analyst", "related_skills": {"listed": ["SQL", "Python"]}}, {"title": "Data Analyst"}]
    assert api.practice_skills(plan, jobs) == ["SQL", "Git"]
    assert api.practice_skills(plan, jobs, overview=True) == ["SQL", "Git", "Python"]
    assert api.practice_skills({}, jobs[1:]) == []


def test_practice_topics_use_one_name_per_skill_and_link_plan_alternatives():
    plan = {"to_build": [{"kind": "skill", "label": "Pandas or scikit-learn"}, {"kind": "skill", "label": "ML"}],
            "show_on_resume": [{"label": "machine learning"}, {"label": "sklearn"}]}
    jobs = [{"listed_skills": ["Machine Learning", "LLM", "LLMs", "RAG", "retrieval augmented generation",
                               "time-series", "time series", "scikit-learn", "Spark", "PySpark"]}]
    topics = api.practice_skills(plan, jobs, overview=True)
    assert topics == ["Pandas", "scikit-learn", "ML", "LLM", "RAG", "time-series", "Spark", "PySpark"]
    assert plan["to_build"][0]["practice_topics"] == ["Pandas", "scikit-learn"]
    assert [item["practice_topics"] for item in plan["show_on_resume"]] == [["ML"], ["scikit-learn"]]


def test_scoped_practice_accepts_individual_skills_only(monkeypatch, model):
    plan = {"to_build": [{"kind": "skill", "label": "Pandas or scikit-learn"}]}
    job = {"job_id": "a", "title": "ML Intern", "listed_skills": ["Keras"], "plan": plan}
    monkeypatch.setattr(api, "read_result", lambda run_id: {"phase": "complete", "jobs": [job], "plan": plan})
    monkeypatch.setenv("CAREERGRAPH_OFFLINE", "1")
    for topic in ("Pandas", "scikit-learn"):
        assert client.post(URL, json={**START, "job_id": "a", "topic": topic}).status_code == 200
    for topic in ("Pandas or scikit-learn", "Keras"):
        assert client.post(URL, json={**START, "job_id": "a", "topic": topic}).status_code == 422
    model.assert_not_called()


def test_practice_uses_listed_skills_when_only_prose_is_saved(monkeypatch, model):
    labels = ["$35/Hr USD", "California Hourly Rate:", "Expected Compensation:",
              "The anticipated hourly rate for this position is listed below.", "Experience analyzing data"]
    plan = {"to_build": [{"kind": "capability", "label": label} for label in labels], "show_on_resume": []}
    jobs = [{"job_id": "a", "title": "ML Intern", "related_skills": None},
            {"job_id": "b", "title": "Engineer", "listed_skills": ["SQL", "SQL"],
             "related_skills": {"listed": ["sql", "Python"], "often_also": [{"skill": "Git"}]}},
            {"job_id": "c", "title": "ML Intern", "listed_skills": ["python", "C++", "Spark", "R", "Excel"]}]
    monkeypatch.setattr(api, "read_result", lambda run_id: {"phase": "complete", "jobs": jobs, "plan": plan})
    monkeypatch.setenv("CAREERGRAPH_OFFLINE", "1")
    result = client.get(URL.replace("/practice", "/result")).json()
    assert result["practice_skills"] == ["Python", "SQL", "C++", "Spark", "R", "Excel"]
    assert result["jobs"][0]["practice_skills"] == []
    assert result["jobs"][1]["practice_skills"] == ["SQL", "Python"]
    for label in labels + ["Git", "ML Intern", "Engineer"]:
        assert client.post(URL, json={**START, "topic": label}).status_code == 422
    assert client.post(URL, json={**START, "topic": "Python"}).status_code == 200
    assert client.post(URL, json={**START, "topic": "Excel"}).status_code == 200
    model.assert_not_called()


@pytest.mark.parametrize("mode, topic", [("learn", "Spark"), ("interview", "Engineer")])
def test_scoped_practice_uses_only_the_selected_posting(monkeypatch, model, mode, topic):
    jobs = [{"job_id": "a", "title": "Engineer", "listed_skills": ["Java"]},
            {"job_id": "b", "title": "Engineer", "company": "PRIVATE COMPANY", "notes": [{"text": "PRIVATE NOTE"}],
             "listed_skills": ["Spark", "SQL"], "plan": {"to_build": [{"kind": "skill", "label": "Spark"}]}}]
    result = {"phase": "complete", "plan": {"to_build": []}, "jobs": jobs, "resume": {"lines": ["PRIVATE RESUME"]}}
    monkeypatch.setattr(api, "read_result", lambda run_id: result)
    create = model.return_value.__enter__.return_value.chat.completions.create
    create.return_value.choices = [Mock(message=Mock(content='{"question":"How would you test this?"}'), finish_reason="stop")]
    # SQL is a posting skill but this job has a specific plan. Its only practice skill is Spark.
    assert client.post(URL, json={**START, "job_id": "b"}).status_code == 422
    assert client.post(URL, json={"mode": "interview", "topic": "Engineer"}).status_code == 422
    model.assert_not_called()
    assert client.post(URL, json={"mode": mode, "topic": topic, "job_id": "b"}).status_code == 200
    messages = create.call_args.kwargs["messages"]
    assert json.loads(messages[1]["content"]) == {"topic": topic, "role": "Engineer", "listed_skills": ["Spark", "SQL"]}
    assert "PRIVATE" not in str(messages) and "Java" not in str(messages)


@pytest.mark.parametrize("mode, topic", [("learn", "SQL"), ("interview", "Data Analyst")])
def test_offline_conversation_continues_until_the_user_finishes(monkeypatch, model, mode, topic):
    monkeypatch.setenv("CAREERGRAPH_OFFLINE", "1")
    start = {"mode": mode, "topic": topic}
    history = []
    for _ in range(13):
        response = client.post(URL, json={**start, "history": history[-10:]})
        assert response.status_code == 200
        body = response.json()
        assert body["offline"] and body["question"] and "exercise" not in body
        if history:
            assert body["question"] != history[-1]["question"]
        if mode == "interview":
            assert body["feedback"] == ""
        history.append({"question": body["question"], "feedback": body["feedback"], "answer": "I would check the data."})
    summary = client.post(URL, json={**start, "history": history[-10:], "finish": True}).json()
    assert summary["question"] == "" and summary["feedback"] and summary["exercise"]
    model.assert_not_called()


def test_git_preset_teaches_the_command_then_checks_its_effect(monkeypatch, model):
    monkeypatch.setenv("CAREERGRAPH_OFFLINE", "1")
    monkeypatch.setattr(api, "get_result", lambda run_id: {"phase": "complete", "practice_skills": ["Git"]})
    start = {**START, "topic": "Git"}
    opening = client.post(URL, json=start).json()
    turn = {"question": opening["question"], "feedback": opening["feedback"], "answer": "idk"}
    hint = client.post(URL, json={**start, "history": [{**turn, "answer": "Give me a hint."}]}).json()
    assert "switch" in hint["feedback"] and "git switch -c clean-data" not in hint["feedback"]
    after_hint = [{**turn, "answer": "Give me a hint."},
                  {"question": hint["question"], "feedback": hint["feedback"], "answer": "Show me an example."}]
    for history in ([turn], [{**turn, "answer": "Show me an example."}], after_hint):
        reply = client.post(URL, json={**start, "history": history}).json()
        assert "git switch -c clean-data" in reply["feedback"]
        assert reply["question"] == "Which branch gets your next commit?"
    model.assert_not_called()


def test_follow_up_uses_the_answer_but_not_the_resume(model):
    create = model.return_value.__enter__.return_value.chat.completions.create
    reply = '{"question":"What if a customer has no orders?","feedback":"Grouping avoids duplicates."}'
    create.return_value.choices = [Mock(message=Mock(content=reply), finish_reason="stop")]
    turn = {**TURN, "feedback": "Some customers buy twice."}
    response = client.post(URL, json={**START, "history": [turn]})
    assert response.status_code == 200
    assert response.json() == {"offline": False, "question": "What if a customer has no orders?",
                               "feedback": "Grouping avoids duplicates."}
    prompt = str(create.call_args.kwargs["messages"])
    assert "SQL" in prompt and TURN["answer"] in prompt and "PRIVATE RESUME LINE" not in prompt
    assert json.loads(create.call_args.kwargs["messages"][-2]["content"]) == {
        "feedback": turn["feedback"], "question": turn["question"]}


def test_guided_practice_shows_each_question_once(model):
    create = model.return_value.__enter__.return_value.chat.completions.create
    reply = {"feedback": "Equal IDs form one group. How many groups are there?", "question": "How many groups are there?"}
    create.return_value.choices = [Mock(message=Mock(content=json.dumps(reply)), finish_reason="stop")]
    response = client.post(URL, json=START)
    assert response.json() == {"offline": False, "question": reply["question"], "feedback": "Equal IDs form one group."}
    prompt = create.call_args.kwargs["messages"][0]["content"]
    assert "No Markdown tables" in prompt and "Never put a question in feedback" in prompt


def test_guided_lesson_can_teach_after_ten_messages(model):
    create = model.return_value.__enter__.return_value.chat.completions.create
    reply = '{"question":"How many groups would these rows form?", "feedback":"Equal IDs form one group."}'
    create.return_value.choices = [Mock(message=Mock(content=reply), finish_reason="stop")]
    response = client.post(URL, json={**START, "history": [TURN] * 9 + [{**TURN, "answer": "idk"}]})
    assert response.status_code == 200
    assert response.json()["question"] and response.json()["feedback"]
    messages = create.call_args.kwargs["messages"]
    assert messages[-1]["content"] == "idk"
    assert "show the actual solution" in messages[0]["content"]


def test_interview_saves_feedback_for_user_requested_debrief(model):
    create = model.return_value.__enter__.return_value.chat.completions.create
    reply = '{"question":"Why did you choose that approach?", "feedback":"This should not appear during the interview."}'
    create.return_value.choices = [Mock(message=Mock(content=reply), finish_reason="stop")]
    interview = {"mode": "interview", "topic": "Data Analyst", "job_id": "job-a", "history": [TURN] * 3}
    response = client.post(URL, json=interview)
    assert response.json() == {"question": "Why did you choose that approach?", "feedback": "", "offline": False}
    assert "Stay in character" in create.call_args.kwargs["messages"][0]["content"]
    assert json.loads(create.call_args.kwargs["messages"][-2]["content"]) == {"question": TURN["question"]}
    followup = '{"question":"How did you check the result?", "feedback":null}'
    create.return_value.choices = [Mock(message=Mock(content=followup), finish_reason="stop")]
    assert client.post(URL, json=interview).json()["question"] == "How did you check the result?"
    debrief = '{"feedback":"You identified the grouping key. Explain how you would check for null IDs."}'
    create.return_value.choices = [Mock(message=Mock(content=debrief), finish_reason="stop")]
    summary = client.post(URL, json={**interview, "finish": True}).json()
    assert summary["question"] == "" and "null IDs" in summary["feedback"]
    assert "End the interview" in create.call_args.kwargs["messages"][0]["content"]


def test_coach_finishes_with_an_exercise(model):
    create = model.return_value.__enter__.return_value.chat.completions.create
    reply = '{"feedback":"The grouping key matters.", "exercise":"Check for duplicate customer IDs."}'
    create.return_value.choices = [Mock(message=Mock(content=reply), finish_reason="stop")]
    response = client.post(URL, json={**START, "history": [TURN], "finish": True})
    assert response.status_code == 200
    assert response.json()["question"] == ""
    assert response.json()["exercise"] == "Check for duplicate customer IDs."


@pytest.mark.parametrize("content", ["bad JSON", "{}", '{"question":"  "}'])
def test_incomplete_coach_reply_allows_retry(model, content):
    create = model.return_value.__enter__.return_value.chat.completions.create
    create.return_value.choices = [Mock(message=Mock(content=content), finish_reason="stop")]
    assert client.post(URL, json=START).status_code == 503
    create.assert_called_once()


def test_provider_errors_are_private(model, caplog):
    model.side_effect = RuntimeError("private provider details")
    response = client.post(URL, json=START)
    assert response.status_code == 503
    assert "private provider details" not in response.text
    assert "RuntimeError" in caplog.text and "private provider details" not in caplog.text


@pytest.mark.parametrize("change", [
    {"topic": "not in these results"}, {"mode": "other"}, {"history": [TURN] * 11}, {"finish": True},
    {"history": [{**TURN, "feedback": "x" * 1001}]}, {"finish": "yes", "history": [TURN]},
    {"mode": "interview"}, {"topic": "Data Analyst"}, {"job_id": "missing"}, {"job_id": ""},
    {"job_id": "job-b", "topic": "Python"}, {"job_id": "job-a", "mode": "interview", "topic": "Data Engineer"},
    {"mode": "interview", "topic": "Data Analyst", "job_id": "missing"},
    {"history": [{**TURN, "answer": "  "}]}, {"history": [{**TURN, "answer": "x" * 1201}]},
])
def test_invalid_practice_never_calls_model(model, change):
    assert client.post(URL, json={**START, **change}).status_code == 422
    model.assert_not_called()


def test_practice_waits_for_final_results(model, monkeypatch):
    monkeypatch.setattr(api, "get_result", lambda run_id: {"phase": "partial", "jobs": []})
    assert client.post(URL, json=START).status_code == 409
    model.assert_not_called()
