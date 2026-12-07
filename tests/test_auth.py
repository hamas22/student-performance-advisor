import json

import pytest

import auth
from app import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "STORAGE", tmp_path)
    monkeypatch.setattr(auth, "USERS_PATH", tmp_path / "users.json")
    monkeypatch.setattr(auth, "SESSIONS_PATH", tmp_path / "sessions.json")
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_signup_saves_user_id_and_hash(client):
    response = client.post("/auth/signup", json={"email": "Student@gmail.com", "password": "secret-pass"})
    assert response.status_code == 201
    user = response.json["user"]
    assert user["email"] == "student@gmail.com"
    assert "password" not in user
    assert "password_hash" not in user

    saved = json.loads((auth.USERS_PATH).read_text(encoding="utf-8"))
    assert len(saved["users"]) == 1
    row = saved["users"][0]
    assert row["user_id"] == user["user_id"]
    assert row["password_hash"].startswith("pbkdf2_sha256$")
    assert "secret-pass" not in row["password_hash"]


def test_login_cookie_identifies_the_student_until_logout(client):
    client.post("/auth/signup", json={"email": "student@gmail.com", "password": "secret-pass"})
    login = client.post("/auth/login", json={"email": "student@gmail.com", "password": "secret-pass"})
    assert login.status_code == 200
    assert "session_token" in login.headers.get("Set-Cookie", "")

    me = client.get("/auth/me")
    assert me.json["user"]["email"] == "student@gmail.com"

    sessions = json.loads(auth.SESSIONS_PATH.read_text(encoding="utf-8"))
    assert sessions["sessions"][0]["user_id"] == me.json["user"]["user_id"]

    logout = client.post("/auth/logout", json={})
    assert logout.status_code == 200
    assert client.get("/auth/me").json["user"] is None
    assert json.loads(auth.SESSIONS_PATH.read_text(encoding="utf-8"))["sessions"] == []


def test_rejects_duplicate_email_and_wrong_password(client):
    client.post("/auth/signup", json={"email": "student@gmail.com", "password": "secret-pass"})
    again = client.post("/auth/signup", json={"email": "student@gmail.com", "password": "secret-pass"})
    assert again.status_code == 409
    wrong = client.post("/auth/login", json={"email": "student@gmail.com", "password": "wrong-pass"})
    assert wrong.status_code == 401
    assert client.get("/auth/me").json["user"] is None
