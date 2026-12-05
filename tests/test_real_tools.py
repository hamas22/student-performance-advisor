"""Calls the saved regression model, ChromaDB, and Neo4j directly."""
import json

import pytest

from graph import KnowledgeGraph
from rag import search_documents
from regression import predict_performance
import agent


def test_real_regression_returns_a_score():
    result = predict_performance(
        submitted_assignments=8,
        missed_assignments=1,
        platform_activity=500,
        previous_attempts=0,
    )
    assert result["model_name"] == "HistGradientBoostingRegressor"
    assert result["scale"] == "0-100"
    assert 0 <= result["predicted_score"] <= 100
    assert isinstance(result["predicted_score"], float)


def test_real_chroma_search_returns_a_source():
    result = search_documents("statistics mean median")
    assert result["sources"]
    assert any("statistic" in source.lower() for source in result["sources"])
    assert result["retrieved_chunks"]


def test_real_neo4j_prerequisites():
    graph = KnowledgeGraph()
    try:
        graph.connect()
        rows = graph.get_prerequisites("Machine Learning")
    except RuntimeError as error:
        pytest.skip(str(error))
    finally:
        graph.close()
    names = {row["prerequisite"] for row in rows}
    assert {"Python", "Statistics", "Linear Algebra"} <= names


def test_real_scenario_comparison_states_it_is_hypothetical():
    raw = agent.compare_study_scenarios(
        submitted_assignments=4,
        missed_assignments=2,
        platform_activity=100,
        previous_attempts=1,
        alternative_submitted_assignments=8,
        alternative_missed_assignments=0,
        alternative_platform_activity=500,
        alternative_previous_attempts=1,
    )
    result = json.loads(raw)
    assert result["hypothetical"] is True
    assert "not a guaranteed" in result["note"]
    assert 0 <= result["current_score"] <= 100
    assert 0 <= result["hypothetical_score"] <= 100
    assert result["difference"] == round(
        result["hypothetical_score"] - result["current_score"], 2
    )


def test_agent_loop_uses_the_real_regression_model():
    from langchain_core.messages import AIMessage

    class ScriptedModel:
        def __init__(self):
            self.calls = 0

        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            self.calls += 1
            if self.calls == 1:
                return AIMessage(content="", tool_calls=[{
                    "id": "score",
                    "name": "predict_academic_performance",
                    "args": {
                        "submitted_assignments": 8,
                        "missed_assignments": 1,
                        "platform_activity": 500,
                        "previous_attempts": 0,
                    },
                    "type": "tool_call",
                }])
            return AIMessage(content="The regression model returned a score out of 100.")

    result = agent.run_agent(
        "Predict my score from 8 submissions, 1 miss, 500 clicks, and 0 attempts.",
        llm=ScriptedModel(),
    )
    assert result["iteration_count"] == 2
    assert 0 <= result["predicted_score"] <= 100
    assert result["logs"][0]["tool_output"][0]["output"]["model_name"] == "HistGradientBoostingRegressor"
