
import pytest

from app import app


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


def test_chat_missing_question(client):
    response = client.post("/chat", json={})
    assert response.status_code == 400


def test_predict_missing_student(client):
    response = client.post("/predict", json={})
    assert response.status_code == 400


def test_agent_failure_does_not_leak(client, monkeypatch):

    def fail(question, context=None):
        raise RuntimeError("private exception")

    monkeypatch.setattr("agent.run_agent", fail)

    response = client.post(
        "/chat",
        json={"question": "Find study materials about Python"},
    )

    assert response.status_code == 503
    assert response.json["status"] == "service_unavailable"
    assert "private exception" not in response.json["error"]
