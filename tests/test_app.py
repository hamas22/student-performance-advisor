
import pytest

from app import app
from agent import classify_question


@pytest.fixture
def client():
    app.config["TESTING"] = True

    with app.test_client() as client:
        yield client


def test_home(client):
    response = client.get("/")
    assert response.status_code == 200


def test_health(client):
    response = client.get("/health")
    assert response.json["status"] == "healthy"


def test_ml_routing():
    assert classify_question(
        "Predict my academic performance"
    )["route"] == "ml"


def test_rag_routing():
    assert classify_question(
        "Find study materials about Python"
    )["route"] == "rag"


def test_neo4j_routing():
    assert classify_question(
        "What are the prerequisites for Machine Learning?"
    )["route"] == "neo4j"


def test_database_routing():
    assert classify_question(
        "Show my assessment history"
    )["route"] == "database"


def test_unknown_routing():
    assert classify_question(
        "Tell me about the weather"
    )["route"] == "unknown"


def test_chat_missing_question(client):
    response = client.post("/chat", json={})
    assert response.status_code == 400


def test_predict_missing_student(client):
    response = client.post("/predict", json={})
    assert response.status_code == 400


def test_rag_unavailable(client, monkeypatch):

    def fake_search(question):
        raise RuntimeError("ChromaDB unavailable")

    monkeypatch.setattr(
        "agent.search_documents",
        fake_search
    )

    response = client.post(
        "/chat",
        json={"question": "Find study materials about Python"}
    )

    assert response.status_code == 503


def test_neo4j_unavailable(client, monkeypatch):

    from graph import KnowledgeGraph

    def fake_connect(self):
        raise RuntimeError("Neo4j unavailable")

    monkeypatch.setattr(
        KnowledgeGraph,
        "connect",
        fake_connect
    )

    response = client.post(
        "/chat",
        json={
            "question": (
                "What are the prerequisites for Machine Learning?"
            )
        }
    )

    assert response.status_code == 503
    assert response.json["status"] == "service_unavailable"
