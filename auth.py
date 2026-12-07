"""Local accounts stored in JSON files.

user_id is permanent and created once at sign-up.
session_token is a random login key stored in a cookie and in sessions.json.
The browser sends that cookie on later requests, so the backend knows who is signed in.
"""
import hashlib
import json
import os
import re
import secrets
import threading
import uuid
from pathlib import Path

from flask import jsonify, request

BASE = Path(__file__).resolve().parent
STORAGE = BASE / "storage"
USERS_PATH = STORAGE / "users.json"
SESSIONS_PATH = STORAGE / "sessions.json"
COOKIE_NAME = "session_token"

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_LOCK = threading.Lock()


def _empty_users():
    return {"users": []}


def _empty_sessions():
    return {"sessions": []}


def _read(path, empty):
    STORAGE.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        return empty()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return empty()
    if not isinstance(data, dict):
        return empty()
    return data


def _write(path, data):
    STORAGE.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def hash_password(password):
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("ascii"), 200_000)
    return f"pbkdf2_sha256${salt}${digest.hex()}"


def verify_password(password, stored):
    try:
        algorithm, salt, digest = stored.split("$", 2)
    except (AttributeError, ValueError):
        return False
    if algorithm != "pbkdf2_sha256":
        return False
    check = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("ascii"), 200_000).hex()
    return secrets.compare_digest(check, digest)


def public_user(user):
    return {"user_id": user["user_id"], "email": user["email"]}


def signup(email, password):
    email = str(email or "").strip().lower()
    if not EMAIL_RE.fullmatch(email) or len(email) > 254:
        return None, "Enter a valid email."
    if not isinstance(password, str) or not 8 <= len(password) <= 128:
        return None, "Use a password between 8 and 128 characters."
    with _LOCK:
        data = _read(USERS_PATH, _empty_users)
        users = data.get("users")
        if not isinstance(users, list):
            users = []
            data["users"] = users
        if any(isinstance(user, dict) and user.get("email") == email for user in users):
            return None, "An account with this email already exists."
        user = {
            "user_id": str(uuid.uuid4()),
            "email": email,
            "password_hash": hash_password(password),
        }
        users.append(user)
        _write(USERS_PATH, data)
    return user, None


def login(email, password):
    email = str(email or "").strip().lower()
    password = password if isinstance(password, str) else ""
    with _LOCK:
        data = _read(USERS_PATH, _empty_users)
        user = next(
            (
                item for item in data.get("users", [])
                if isinstance(item, dict) and item.get("email") == email
            ),
            None,
        )
        if not user or not verify_password(password, user.get("password_hash")):
            return None, "Email or password is incorrect."
        token = secrets.token_urlsafe(32)
        sessions = _read(SESSIONS_PATH, _empty_sessions)
        rows = sessions.get("sessions")
        if not isinstance(rows, list):
            rows = []
            sessions["sessions"] = rows
        rows.append({"session_token": token, "user_id": user["user_id"]})
        _write(SESSIONS_PATH, sessions)
    return {"session_token": token, "user": public_user(user)}, None


def logout(token):
    if not token:
        return
    with _LOCK:
        sessions = _read(SESSIONS_PATH, _empty_sessions)
        rows = sessions.get("sessions")
        if not isinstance(rows, list):
            return
        sessions["sessions"] = [row for row in rows if row.get("session_token") != token]
        _write(SESSIONS_PATH, sessions)


def user_from_token(token):
    if not token:
        return None
    with _LOCK:
        sessions = _read(SESSIONS_PATH, _empty_sessions)
        row = next(
            (
                item for item in sessions.get("sessions", [])
                if isinstance(item, dict) and item.get("session_token") == token
            ),
            None,
        )
        if not row:
            return None
        users = _read(USERS_PATH, _empty_users)
        user = next(
            (
                item for item in users.get("users", [])
                if isinstance(item, dict) and item.get("user_id") == row.get("user_id")
            ),
            None,
        )
    if not user:
        return None
    return public_user(user)


def _set_session_cookie(response, token):
    response.set_cookie(
        COOKIE_NAME,
        token,
        httponly=True,
        samesite="Lax",
        path="/",
        max_age=60 * 60 * 24 * 7,
    )
    return response


def register_auth(app):
    @app.post("/auth/signup")
    def auth_signup():
        body = request.get_json(silent=True) or {}
        if not isinstance(body, dict):
            return jsonify(error="Invalid request."), 400
        user, error = signup(body.get("email"), body.get("password"))
        if error:
            status = 409 if "already exists" in error else 400
            return jsonify(error=error), status
        return jsonify(user=public_user(user)), 201

    @app.post("/auth/login")
    def auth_login():
        body = request.get_json(silent=True) or {}
        if not isinstance(body, dict):
            return jsonify(error="Invalid request."), 400
        result, error = login(body.get("email"), body.get("password"))
        if error:
            return jsonify(error=error), 401
        response = jsonify(user=result["user"])
        return _set_session_cookie(response, result["session_token"])

    @app.post("/auth/logout")
    def auth_logout():
        logout(request.cookies.get(COOKIE_NAME))
        response = jsonify(ok=True)
        response.delete_cookie(COOKIE_NAME, path="/")
        return response

    @app.get("/auth/me")
    def auth_me():
        return jsonify(user=user_from_token(request.cookies.get(COOKIE_NAME)))
