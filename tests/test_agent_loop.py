"""LangGraph loop tests. A scripted model stands in for Ollama."""
import json

from langchain_core.messages import AIMessage

import agent


class ScriptedModel:
    def __init__(self, steps):
        self.steps = list(steps)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        step = self.steps.pop(0)
        if step["type"] == "tool":
            return AIMessage(content="", tool_calls=[{
                "id": step.get("id", "call-1"),
                "name": step["name"],
                "args": step.get("args") or {},
                "type": "tool_call",
            }])
        return AIMessage(content=step["content"])


def test_stops_early_after_one_tool(monkeypatch):
    monkeypatch.setattr(agent, "search_study_materials", lambda query: json.dumps({
        "query": query,
        "sources": ["statistics.txt"],
        "passages": [{"source": "statistics.txt", "content": "Mean and variance."}],
    }))
    model = ScriptedModel([
        {"type": "tool", "name": "search_study_materials", "args": {"query": "statistics"}},
        {"type": "text", "content": "Statistics covers mean and variance. Source: statistics.txt."},
    ])
    result = agent.run_agent("Give me study material about statistics.", llm=model)
    assert result["iteration_count"] == 2
    assert result["iteration_count"] < 5
    assert result["sources"] == ["statistics.txt"]
    assert result["logs"][0]["action"] == "tool_call"
    assert result["logs"][0]["tool_output"][0]["tool"] == "search_study_materials"
    assert "statistics.txt" in result["answer"]


def test_several_tools_then_stop(monkeypatch):
    monkeypatch.setattr(agent, "query_course_graph", lambda course, info: json.dumps({
        "course": course,
        "prerequisites": [{"prerequisite": "Python", "course": course}],
    }))
    monkeypatch.setattr(agent, "search_study_materials", lambda query: json.dumps({
        "query": query,
        "sources": ["statistics.txt"],
        "passages": [{"source": "statistics.txt", "content": "Study statistics regularly."}],
    }))
    model = ScriptedModel([
        {"type": "tool", "id": "c1", "name": "query_course_graph", "args": {"course": "Machine Learning", "info": "prerequisites"}},
        {"type": "tool", "id": "c2", "name": "search_study_materials", "args": {"query": "statistics"}},
        {"type": "text", "content": "Prerequisites include Python. Study material comes from statistics.txt."},
    ])
    result = agent.run_agent(
        "List Machine Learning prerequisites and give me Statistics study material.",
        llm=model,
    )
    assert result["iteration_count"] == 3
    assert [entry["action"] for entry in result["logs"]] == ["tool_call", "tool_call", "final_answer"]
    assert "Python" in result["answer"]


def test_iteration_limit_ends_with_unresolved_summary(monkeypatch):
    monkeypatch.setattr(agent, "search_study_materials", lambda query: json.dumps({
        "sources": ["python_basics.txt"],
        "passages": [{"source": "python_basics.txt", "content": "Variables store values."}],
    }))
    steps = [
        {"type": "tool", "id": f"c{i}", "name": "search_study_materials", "args": {"query": f"python {i}"}}
        for i in range(5)
    ]
    steps.append({"type": "text", "content": "Found python_basics.txt. The score request is still unresolved."})
    result = agent.run_agent("Keep searching and also predict my score.", llm=ScriptedModel(steps))
    assert result["iteration_count"] == 5
    assert result["logs"][-1]["action"] == "final_answer"
    assert "unresolved" in result["answer"]
    assert len(result["logs"][-2]["tool_output"]) == 1


def test_tool_error_does_not_crash(monkeypatch):
    def broken(query):
        raise RuntimeError("chroma down")

    monkeypatch.setattr(agent, "search_study_materials", broken)
    model = ScriptedModel([
        {"type": "tool", "name": "search_study_materials", "args": {"query": "python"}},
        {"type": "text", "content": "Study-material search is unavailable, so I cannot cite a source."},
    ])
    result = agent.run_agent("Explain Python functions.", llm=model)
    assert result["logs"][0]["tool_output"][0]["output"]["error"]
    assert "unavailable" in result["answer"]


def test_regression_tool_returns_a_number(monkeypatch):
    monkeypatch.setattr(agent, "predict_academic_performance", lambda **kwargs: json.dumps({
        "predicted_score": 76.5,
        "scale": "0-100",
        "model_name": "HistGradientBoostingRegressor",
    }))
    model = ScriptedModel([
        {"type": "tool", "name": "predict_academic_performance", "args": {
            "submitted_assignments": 8,
            "missed_assignments": 1,
            "platform_activity": 500,
            "previous_attempts": 0,
        }},
        {"type": "text", "content": "The regression model predicts 76.5 out of 100."},
    ])
    result = agent.run_agent(
        "Predict my score. I submitted 8, missed 1, have 500 clicks, and 0 previous attempts.",
        llm=model,
    )
    assert result["predicted_score"] == 76.5
    assert result["iteration_count"] == 2
