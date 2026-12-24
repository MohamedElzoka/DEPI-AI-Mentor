"""
End-to-end checks for the supervisor graph.

The LLM is replaced by a deterministic stub and the RAG retriever by a fixed
chunk, so the test exercises the real graph, the real agents and the real
FastAPI endpoints without an OpenAI key or a database server.
"""

import json
import os

os.environ.setdefault("DATABASE_URL", "sqlite:///./data/test_depi_mentor.db")
os.environ.setdefault("OPENAI_API_KEY", "test-key")

import pytest

import rag.retriever as retriever_mod
from agents.base import BaseAgent
from agents.supervisor import MAX_STEPS_PER_TURN, run_turn

WEEKS = [
    {"week": 1, "topic": "Python basics", "subtopics": ["variables", "loops"]},
    {"week": 2, "topic": "SQL basics", "subtopics": ["select", "joins"]},
    {"week": 3, "topic": "Power BI", "subtopics": ["visuals", "dax"]},
]


def _fake_call_llm(
    self,
    system_prompt,
    user_message,
    history=None,
    json_mode=False,
    temperature=0.4,
    max_tokens=2000,
):
    """Deterministic stand-in for the model, keyed on the requested JSON shape."""
    if '"scores"' in user_message:
        return json.dumps(
            {
                "scores": {"python": 0.5, "sql": 0.4, "statistics": 0.3, "excel": 0.6, "power_bi": 0.2},
                "overall_level": "Intermediate",
                "strengths": ["excel"],
                "weaknesses": ["power_bi"],
                "summary": "Solid foundations with room to grow in BI tooling.",
            }
        )
    if "JSON array" in user_message:
        return json.dumps(WEEKS)
    if '"title": "<assignment title>"' in user_message:
        return json.dumps(
            {
                "title": "Week 1 practice",
                "type": "code",
                "difficulty": "Intermediate",
                "description": "Write a function that sums even numbers.",
                "tasks": ["Write it", "Test it", "Explain it"],
                "evaluation_criteria": {
                    "correctness": "returns the right sum",
                    "code_quality": "readable",
                    "best_practices": "docstring",
                },
                "starter_code": "def sum_even(nums):\n    pass\n",
                "expected_output": "12",
            }
        )
    if '"correctness_score"' in user_message:
        return json.dumps(
            {
                "correctness_score": 8,
                "quality_score": 7,
                "best_practices_score": 7,
                "final_score": 75.0,
                "passed": True,
                "feedback": "Good work overall.",
                "strengths": ["clear code"],
                "improvements": ["add tests"],
            }
        )
    if '"overall_score"' in user_message:
        return json.dumps(
            {
                "overall_score": 78,
                "technical_score": 80,
                "communication_score": 75,
                "per_question_feedback": [],
                "strengths": ["clear answers"],
                "improvements": ["more depth"],
                "hiring_recommendation": "Yes",
                "summary": "Ready for entry-level interviews.",
            }
        )
    if '"recommended_roles"' in user_message:
        return json.dumps(
            {
                "recommended_roles": [{"title": "Junior Data Analyst", "fit_score": "High", "reason": "matches track"}],
                "skills_gap": ["advanced SQL"],
                "cv_tips": ["add metrics"],
                "linkedin_tips": ["add projects"],
                "next_steps": ["apply to 5 roles"],
                "certifications": [{"name": "PL-300", "provider": "Microsoft", "priority": "High"}],
                "summary": "Strong candidate for junior analytics roles.",
            }
        )
    return "Here is a short study tip for this topic."


@pytest.fixture(autouse=True)
def stub_llm_and_retriever(monkeypatch):
    monkeypatch.setattr(BaseAgent, "_call_llm", _fake_call_llm)
    monkeypatch.setattr(
        retriever_mod.RAGRetriever,
        "retrieve_as_list",
        lambda self, query, top_k=None: [
            {"source": "knowledge_base.txt", "text": "Loops repeat a block of code."}
        ],
    )


def _new_state():
    return {
        "student_id": None,
        "student_name": "Test Student",
        "student_email": "test@example.com",
        "track": "Data Analysis",
        "messages": [],
        "current_week": 1,
        "next_agent": "assessment",
    }


def _assistant_messages(state):
    return [m for m in state.get("messages", []) if m["role"] == "assistant"]


def test_first_turn_asks_exactly_one_question():
    """The old graph ran the whole pipeline and died with GraphRecursionError."""
    state = _new_state()
    state["messages"].append({"role": "user", "content": "Hi, I want to learn data analysis."})

    result = run_turn(state)

    replies = _assistant_messages(result)
    assert len(replies) == 1, f"one question per turn expected, got {len(replies)}"
    assert "[PYTHON]" in replies[0]["content"]
    assert result["next_agent"] == "assessment"
    assert result["step_count"] <= MAX_STEPS_PER_TURN


def test_answers_advance_through_the_assessment_and_into_the_path():
    state = _new_state()
    state["messages"].append({"role": "user", "content": "Hi"})

    seen_topics = []
    for _ in range(5):
        state = run_turn(state)
        seen_topics.append(_assistant_messages(state)[-1]["content"].split("]")[0] + "]")
        assert state["next_agent"] == "assessment"
        state["messages"].append({"role": "user", "content": "my answer"})

    # Sixth turn: every topic has been asked, so the assessment evaluates and
    # the chain moves on to the learning path, content and assignment.
    state = run_turn(state)

    assert seen_topics == ["[PYTHON]", "[SQL]", "[STATISTICS]", "[EXCEL]", "[POWER_BI]"]
    assert state["student_level"] == "Intermediate"
    assert state["learning_path"] == WEEKS
    assert state["current_assignment"]["title"] == "Week 1 practice"
    # The chain ends on evaluation waiting for a submission, not on a loop.
    assert state["next_agent"] == "evaluation"
    assert "Please submit your solution" in _assistant_messages(state)[-1]["content"]


def test_evaluation_without_a_submission_ends_the_turn():
    state = _new_state()
    state["next_agent"] = "evaluation"
    state["messages"] = [{"role": "user", "content": "what now?"}]

    result = run_turn(state)

    assert result["next_agent"] == "evaluation"
    assert result["step_count"] == 1
    assert "Please submit your solution" in _assistant_messages(result)[-1]["content"]


def test_unknown_route_ends_instead_of_looping():
    state = _new_state()
    state["next_agent"] = "not_an_agent"

    result = run_turn(state)

    assert result.get("step_count") == 0
    assert _assistant_messages(result) == []


def test_api_first_chat_message_completes_a_turn():
    from fastapi.testclient import TestClient

    from api.main import app
    from database import create_tables

    create_tables()
    client = TestClient(app)

    reg = client.post(
        "/students/register",
        json={
            "name": "Test Student",
            "email": f"student-{os.getpid()}@example.com",
            "track": "Data Analysis",
        },
    )
    assert reg.status_code == 200, reg.text
    student_id = reg.json()["student_id"]
    initial_state = reg.json()["initial_state"]

    response = client.post(
        "/chat",
        json={
            "student_id": student_id,
            "message": "Hi, I want to learn data analysis.",
            "current_state": initial_state,
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert "[PYTHON]" in body["reply"]
    assert body["next_agent"] == "assessment"
    assert len(body["updated_state"]["messages"]) == 2
