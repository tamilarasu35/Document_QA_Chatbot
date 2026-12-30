"""Tests for Phase 13 per-user data/vector isolation and RQ background job processing."""

from pathlib import Path
from types import SimpleNamespace

import fakeredis
import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.db import Chunk, get_session, init_db
from app.main import _runtime_overrides, app
from app.vector_store import add_chunks
from app.vector_store import query as vector_query
from app.worker import configure_worker

TEST_SECRET = "isolation-test-jwt-secret-key-32-chars-min!"


def _make_pdf_bytes(page_texts: list[str]) -> bytes:
    """Create an in-memory PDF byte payload using PyMuPDF."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(72, 72, 520, 750), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _fake_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic fake embeddings for offline isolation tests."""
    return [[1.0, 0.2, 0.1] for _ in texts]


def _register_and_login(client: TestClient, email: str, password: str = "password123") -> tuple[str, dict[str, str]]:
    """Register a user, log in, and return (user_id, auth_headers)."""
    reg = client.post("/auth/register", json={"email": email, "password": password})
    assert reg.status_code == 201
    user_id = reg.json()["user_id"]
    login = client.post("/auth/login", json={"email": email, "password": password})
    assert login.status_code == 200
    token = login.json()["access_token"]
    return user_id, {"Authorization": f"Bearer {token}"}


@pytest.fixture
def iso_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Return TestClient configured with isolated DB, Chroma, uploads, and sync fakeredis RQ."""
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
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    monkeypatch.setenv("OCR_ENABLED", "false")
    monkeypatch.setenv("SCORE_THRESHOLD", "0.35")
    monkeypatch.setattr("app.embeddings.embed_texts", _fake_embed)

    class _FakeMessages:
        def create(self, **_kwargs):
            return SimpleNamespace(
                content=[SimpleNamespace(text="Secret answer [S1].")],
                usage=SimpleNamespace(input_tokens=50, output_tokens=10),
            )

    monkeypatch.setattr(
        "app.answer.Anthropic",
        lambda api_key=None: SimpleNamespace(messages=_FakeMessages()),
    )

    configure_worker(connection=fakeredis.FakeRedis(), is_async=False)
    _runtime_overrides.clear()
    init_db(db_url)
    try:
        with TestClient(app) as client:
            yield client, db_url, chroma_dir
    finally:
        configure_worker(connection=None, is_async=None)
        _runtime_overrides.clear()


def test_user_a_cannot_access_user_b_resources_and_job_finishes(iso_env) -> None:
    """User A cannot list, view, delete, query, or fetch citations for User B's document (404)."""
    client, db_url, _chroma_dir = iso_env
    _uid_a, headers_a = _register_and_login(client, "usera@example.com")
    _uid_b, headers_b = _register_and_login(client, "userb@example.com")

    pdf_b = _make_pdf_bytes(["User B confidential launch secret code ALPHA-999."])
    up_b = client.post(
        "/documents",
        files={"file": ("SecretB.pdf", pdf_b, "application/pdf")},
        headers=headers_b,
    )
    assert up_b.status_code == 202
    up_data = up_b.json()
    assert up_data["status"] == "processing"
    doc_id_b = up_data["doc_id"]
    job_id_b = up_data["job_id"]

    # Job reaches "finished" (is_async=False ran index_document synchronously via RQ + fakeredis)
    job_resp = client.get(f"/jobs/{job_id_b}", headers=headers_b)
    assert job_resp.status_code == 200
    assert job_resp.json()["status"] == "finished"
    assert job_resp.json()["error"] is None

    # User A cannot see User B's job, document, file, or citation image (all return 404)
    assert client.get(f"/jobs/{job_id_b}", headers=headers_a).status_code == 404
    assert client.get("/documents", headers=headers_a).json() == []
    assert client.get(f"/documents/{doc_id_b}/file", headers=headers_a).status_code == 404
    assert client.delete(f"/documents/{doc_id_b}", headers=headers_a).status_code == 404

    with get_session(db_url) as session:
        chunk_b = session.scalar(select(Chunk).where(Chunk.doc_id == doc_id_b))
        assert chunk_b is not None
        chunk_id_b = chunk_b.chunk_id

    assert client.get(f"/citations/{chunk_id_b}/image", headers=headers_b).status_code == 200
    assert client.get(f"/citations/{chunk_id_b}/image", headers=headers_a).status_code == 404

    # User A querying gets refusal with zero sources from User B
    sess_a = client.post("/sessions", headers=headers_a).json()["session_id"]
    ask_a = client.post(
        "/ask",
        json={"session_id": sess_a, "question": "What is User B's launch secret code?"},
        headers=headers_a,
    )
    assert ask_a.status_code == 200
    assert ask_a.json()["refused"] is True
    assert ask_a.json()["sources"] == []

    # User B's session is also inaccessible to User A (404)
    sess_b = client.post("/sessions", headers=headers_b).json()["session_id"]
    assert client.get(f"/sessions/{sess_b}", headers=headers_a).status_code == 404
    assert client.get(f"/sessions/{sess_b}/messages", headers=headers_a).status_code == 404


def test_same_pdf_uploaded_by_two_users_creates_two_documents(iso_env) -> None:
    """Uploading the exact same PDF under two users creates two independent Document rows."""
    client, _db_url, _chroma_dir = iso_env
    _uid_a, headers_a = _register_and_login(client, "dup_a@example.com")
    _uid_b, headers_b = _register_and_login(client, "dup_b@example.com")

    shared_pdf = _make_pdf_bytes(["Identical shared policy text across two accounts."])

    up_a = client.post(
        "/documents",
        files={"file": ("Shared.pdf", shared_pdf, "application/pdf")},
        headers=headers_a,
    )
    up_b = client.post(
        "/documents",
        files={"file": ("Shared.pdf", shared_pdf, "application/pdf")},
        headers=headers_b,
    )
    assert up_a.status_code == 202
    assert up_b.status_code == 202
    assert up_a.json()["doc_id"] != up_b.json()["doc_id"]

    docs_a = client.get("/documents", headers=headers_a).json()
    docs_b = client.get("/documents", headers=headers_b).json()
    assert len(docs_a) == 1
    assert len(docs_b) == 1
    assert docs_a[0]["doc_id"] != docs_b[0]["doc_id"]
    assert docs_a[0]["chunk_count"] >= 1
    assert docs_b[0]["chunk_count"] >= 1

    # Deleting User A's copy must NOT remove User B's document or vectors
    assert client.delete(f"/documents/{docs_a[0]['doc_id']}", headers=headers_a).status_code == 200
    assert client.get("/documents", headers=headers_a).json() == []
    assert len(client.get("/documents", headers=headers_b).json()) == 1


def test_vector_query_never_returns_other_users_chunks_with_identical_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chroma vector query scoped by user_id strictly excludes another user's identical chunks."""
    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    chroma_dir = tmp_path / "chroma"
    identical_text = "Exact same sentence about quarterly revenue."
    identical_vec = [1.0, 0.0, 0.0]

    add_chunks(
        [
            {
                "chunk_id": "docA_p1_c0",
                "file_name": "report.pdf",
                "page_number": 1,
                "chunk_index": 0,
                "text": identical_text,
                "user_id": "user-A",
            },
            {
                "chunk_id": "docB_p1_c0",
                "file_name": "report.pdf",
                "page_number": 1,
                "chunk_index": 0,
                "text": identical_text,
                "user_id": "user-B",
            },
        ],
        [identical_vec, identical_vec],
        persist_dir=chroma_dir,
        collection_name="docs",
    )

    hits_a = vector_query(
        identical_vec,
        k=10,
        user_id="user-A",
        persist_dir=chroma_dir,
        collection_name="docs",
    )
    assert [h["chunk_id"] for h in hits_a] == ["docA_p1_c0"]

    hits_a_filtered = vector_query(
        identical_vec,
        k=10,
        file_name="report.pdf",
        user_id="user-A",
        persist_dir=chroma_dir,
        collection_name="docs",
    )
    assert [h["chunk_id"] for h in hits_a_filtered] == ["docA_p1_c0"]
