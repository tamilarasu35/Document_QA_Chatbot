"""Tests for Phase 13 JWT authentication, password validation, and expiry checks."""

from pathlib import Path

import fakeredis
import pytest
from fastapi.testclient import TestClient

from app.auth import create_access_token
from app.db import init_db
from app.main import _runtime_overrides, app
from app.worker import configure_worker

TEST_SECRET = "test-jwt-secret-key-at-least-32-chars-long"


@pytest.fixture
def auth_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Return a TestClient configured with temp DB, Chroma, fakeredis, and JWT_SECRET."""
    db_url = f"sqlite:///{(tmp_path / 'app.db').as_posix()}"
    chroma_dir = tmp_path / "chroma"
    upload_dir = tmp_path / "uploads"
    page_images_dir = tmp_path / "page_images"

    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("CHROMA_DIR", str(chroma_dir))
    monkeypatch.setenv("CHROMA_COLLECTION", "docs")
    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("PAGE_IMAGES_DIR", str(page_images_dir))
    monkeypatch.setenv("JWT_SECRET", TEST_SECRET)
    monkeypatch.setenv("JWT_EXPIRE_MINUTES", "60")

    configure_worker(connection=fakeredis.FakeRedis(), is_async=False)
    _runtime_overrides.clear()
    init_db(db_url)
    try:
        with TestClient(app) as client:
            yield client
    finally:
        configure_worker(connection=None, is_async=None)
        _runtime_overrides.clear()


def test_app_refuses_to_start_with_missing_or_short_jwt_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """App lifespan refuses startup when JWT_SECRET is missing or shorter than 32 chars."""
    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'app.db').as_posix()}")
    monkeypatch.delenv("JWT_SECRET", raising=False)
    with pytest.raises(RuntimeError, match="JWT_SECRET"), TestClient(app):
        pass

    monkeypatch.setenv("JWT_SECRET", "too-short-secret")
    with pytest.raises(RuntimeError, match="JWT_SECRET"), TestClient(app):
        pass


def test_register_login_and_auth_failures(auth_client: TestClient) -> None:
    """Register, login, wrong password (401), missing token (401), expired token (401)."""
    # Health is always public
    assert auth_client.get("/health").status_code == 200

    # Short password rejected by validation
    bad_reg = auth_client.post(
        "/auth/register",
        json={"email": "alice@example.com", "password": "short"},
    )
    assert bad_reg.status_code == 422

    # Valid registration
    reg = auth_client.post(
        "/auth/register",
        json={"email": "Alice@Example.com", "password": "strongpassword1"},
    )
    assert reg.status_code == 201
    user_id = reg.json()["user_id"]
    assert reg.json()["email"] == "alice@example.com"
    assert "password_hash" not in reg.json()

    # Duplicate email returns 409
    dup = auth_client.post(
        "/auth/register",
        json={"email": "alice@example.com", "password": "strongpassword2"},
    )
    assert dup.status_code == 409

    # Wrong password returns 401
    wrong = auth_client.post(
        "/auth/login",
        json={"email": "alice@example.com", "password": "wrongpassword"},
    )
    assert wrong.status_code == 401

    # Missing token returns 401 on protected routes
    assert auth_client.get("/documents").status_code == 401
    assert auth_client.post("/sessions").status_code == 401
    assert auth_client.get("/settings").status_code == 401
    assert auth_client.get("/evaluation").status_code == 401

    # Valid login returns bearer JWT
    login = auth_client.post(
        "/auth/login",
        json={"email": "alice@example.com", "password": "strongpassword1"},
    )
    assert login.status_code == 200
    body = login.json()
    assert body["token_type"] == "bearer"
    assert body["access_token"]

    # Valid token grants access
    authed = auth_client.get(
        "/documents",
        headers={"Authorization": f"Bearer {body['access_token']}"},
    )
    assert authed.status_code == 200
    assert authed.json() == []

    # Expired token returns 401
    expired_token = create_access_token(
        user_id,
        "alice@example.com",
        expires_minutes=-5,
    )
    expired_resp = auth_client.get(
        "/documents",
        headers={"Authorization": f"Bearer {expired_token}"},
    )
    assert expired_resp.status_code == 401
    assert "expired" in expired_resp.json()["detail"].lower()
