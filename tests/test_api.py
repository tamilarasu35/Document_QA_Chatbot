"""Tests for Phase 4 FastAPI endpoints and error handling."""

from pathlib import Path
from types import SimpleNamespace

import anthropic
import fakeredis
import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.db import Document, QueryLog, Retrieval, get_session, init_db
from app.main import _runtime_overrides, app
from app.worker import configure_worker

TEST_JWT_SECRET = "api-test-jwt-secret-key-at-least-32-chars!"


def _auth_headers(client: TestClient, email: str = "tester@example.com") -> dict[str, str]:
    """Register and log in a test user and return Bearer authorization headers."""
    client.post("/auth/register", json={"email": email, "password": "password123"})
    login = client.post("/auth/login", json={"email": email, "password": "password123"})
    assert login.status_code == 200
    return {"Authorization": f"Bearer {login.json()['access_token']}"}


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


def _fake_embed_texts(texts: list[str]) -> list[list[float]]:
    """Deterministic fake embeddings for offline API tests."""
    vectors: list[list[float]] = []
    for text in texts:
        lower = text.lower()
        vectors.append(
            [
                float(lower.count("leave") + lower.count("vacation") + 0.2),
                float(lower.count("refund") + lower.count("invoice") + 0.2),
                0.1,
            ]
        )
    return vectors


@pytest.fixture
def api_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> TestClient:
    """Return a FastAPI TestClient wired to temporary SQLite, Chroma, and upload dirs."""
    db_url = f"sqlite:///{(tmp_path / 'app.db').as_posix()}"
    chroma_dir = tmp_path / "chroma"
    upload_dir = tmp_path / "uploads"

    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("CHROMA_DIR", str(chroma_dir))
    monkeypatch.setenv("CHROMA_COLLECTION", "docs")
    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("PAGE_IMAGES_DIR", str(tmp_path / "page_images"))
    monkeypatch.setenv("JWT_SECRET", TEST_JWT_SECRET)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("SCORE_THRESHOLD", "0.35")

    monkeypatch.setattr("app.embeddings.embed_texts", _fake_embed_texts)

    class _FakeMessages:
        def create(self, **kwargs) -> SimpleNamespace:
            return SimpleNamespace(
                content=[SimpleNamespace(text="Employees receive 20 days of annual leave [S1].")],
                usage=SimpleNamespace(input_tokens=500, output_tokens=40),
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
            client.headers.update(_auth_headers(client))
            yield client
    finally:
        configure_worker(connection=None, is_async=None)
        _runtime_overrides.clear()


def test_health_endpoint(api_client: TestClient) -> None:
    """GET /health returns ok status."""
    resp = api_client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_full_flow_upload_ask_history_feedback_delete(
    api_client: TestClient,
) -> None:
    """Verify end-to-end upload, duplicate check, session, ask, history, feedback, and delete."""
    pdf_bytes = _make_pdf_bytes(
        [
            "Leave policy: full-time employees receive 20 days of paid annual leave.",
            "Expense policy: submit receipts within 30 days.",
        ]
    )

    # 1. Upload document (returns 202 and finishes via sync fakeredis RQ worker)
    upload_resp = api_client.post(
        "/documents",
        files={"file": ("Leave_Policy.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_resp.status_code == 202
    doc_data = upload_resp.json()
    assert doc_data["status"] == "processing"
    assert doc_data["job_id"]
    doc_id = doc_data["doc_id"]
    job_resp = api_client.get(f"/jobs/{doc_data['job_id']}")
    assert job_resp.status_code == 200
    assert job_resp.json()["status"] == "finished"

    # 2. Duplicate upload returns 200 with duplicate=True
    dup_resp = api_client.post(
        "/documents",
        files={"file": ("Leave_Policy_copy.pdf", pdf_bytes, "application/pdf")},
    )
    assert dup_resp.status_code == 200
    dup_data = dup_resp.json()
    assert dup_data["doc_id"] == doc_id
    assert dup_data["duplicate"] is True

    # 3. List documents
    list_resp = api_client.get("/documents")
    assert list_resp.status_code == 200
    docs = list_resp.json()
    assert len(docs) == 1
    assert docs[0]["doc_id"] == doc_id
    assert docs[0]["status"] == "ready"
    assert docs[0]["page_count"] == 2
    assert docs[0]["chunk_count"] >= 2
    assert docs[0]["uploaded_at"]

    # 4. Create session
    sess_resp = api_client.post("/sessions")
    assert sess_resp.status_code == 200
    session_id = sess_resp.json()["session_id"]

    # 5. Ask question
    ask_resp = api_client.post(
        "/ask",
        json={"session_id": session_id, "question": "How many days of annual leave?"},
    )
    assert ask_resp.status_code == 200
    ask_data = ask_resp.json()
    assert ask_data["refused"] is False
    assert "[S1]" in ask_data["answer"]
    assert ask_data["citations"] == [{"file_name": "Leave_Policy.pdf", "page_number": 1}]
    assert len(ask_data["sources"]) >= 1
    assert ask_data["sources"][0]["rank"] == 1
    assert len(ask_data["sources"][0]["text"]) <= 300
    assert isinstance(ask_data["latency_ms"], int)
    assert isinstance(ask_data["cost_usd"], float)
    message_id = ask_data["message_id"]

    with get_session() as session:
        assert session.scalar(select(func.count(QueryLog.query_id))) == 1
        assert session.scalar(select(func.count(Retrieval.retrieval_id))) >= 1

    # 6. Get session messages
    hist_resp = api_client.get(f"/sessions/{session_id}/messages")
    assert hist_resp.status_code == 200
    messages = hist_resp.json()
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[0]["content"] == "How many days of annual leave?"
    assert messages[1]["message_id"] == message_id

    # 7. Submit feedback
    fb_resp = api_client.post(
        f"/messages/{message_id}/feedback",
        json={"feedback": "up"},
    )
    assert fb_resp.status_code == 200
    assert fb_resp.json() == {"message_id": message_id, "feedback": "up"}

    # 8. Delete document
    del_resp = api_client.delete(f"/documents/{doc_id}")
    assert del_resp.status_code == 200
    assert api_client.get("/documents").json() == []
    with get_session() as session:
        assert session.scalar(select(func.count(Document.doc_id))) == 0


def test_question_validation_errors_return_422(api_client: TestClient) -> None:
    """Empty/whitespace questions and >2000 char questions return 422."""
    session_id = api_client.post("/sessions").json()["session_id"]

    empty_resp = api_client.post(
        "/ask",
        json={"session_id": session_id, "question": "   "},
    )
    assert empty_resp.status_code == 422

    too_long_resp = api_client.post(
        "/ask",
        json={"session_id": session_id, "question": "a" * 2001},
    )
    assert too_long_resp.status_code == 422


def test_invalid_pdf_uploads_return_400(
    api_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-PDF, corrupt, encrypted, and oversized uploads return 400 with reason."""
    # Non-PDF
    r_non_pdf = api_client.post(
        "/documents",
        files={"file": ("notes.pdf", b"plain text content", "application/pdf")},
    )
    assert r_non_pdf.status_code == 400
    assert r_non_pdf.json()["detail"]

    # Corrupt PDF
    r_corrupt = api_client.post(
        "/documents",
        files={"file": ("corrupt.pdf", b"%PDF-1.4\nbad-bytes", "application/pdf")},
    )
    assert r_corrupt.status_code == 400
    assert r_corrupt.json()["detail"]

    # Encrypted PDF
    plain_bytes = _make_pdf_bytes(["Secret page."])
    enc_path = tmp_path / "encrypted.pdf"
    with pymupdf.open(stream=plain_bytes, filetype="pdf") as doc:
        doc.save(
            str(enc_path),
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw="owner",
            user_pw="user",
        )
    r_encrypted = api_client.post(
        "/documents",
        files={"file": ("encrypted.pdf", enc_path.read_bytes(), "application/pdf")},
    )
    assert r_encrypted.status_code == 400
    assert r_encrypted.json()["detail"]

    # Oversized PDF (with MAX_UPLOAD_MB=0)
    monkeypatch.setenv("MAX_UPLOAD_MB", "0")
    r_oversized = api_client.post(
        "/documents",
        files={"file": ("oversized.pdf", plain_bytes, "application/pdf")},
    )
    assert r_oversized.status_code == 400
    assert r_oversized.json()["detail"]


def test_unknown_ids_return_404(api_client: TestClient) -> None:
    """Unknown doc_id, session_id, and message_id return 404."""
    assert api_client.delete("/documents/missing-doc").status_code == 404
    assert (
        api_client.post(
            "/ask",
            json={"session_id": "missing-session", "question": "Hello?"},
        ).status_code
        == 404
    )
    assert (
        api_client.post(
            "/messages/missing-msg/feedback",
            json={"feedback": "up"},
        ).status_code
        == 404
    )
    assert api_client.get("/sessions/missing-session/messages").status_code == 404


def test_missing_api_key_or_upstream_failure_returns_503(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing API key or upstream Anthropic/OpenAI error returns 503 with safe message."""
    pdf_bytes = _make_pdf_bytes(["Leave policy grants 20 paid leave days."])
    assert (
        api_client.post(
            "/documents",
            files={"file": ("Leave.pdf", pdf_bytes, "application/pdf")},
        ).status_code
        == 202
    )
    session_id = api_client.post("/sessions").json()["session_id"]

    # Missing Anthropic key
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    r_missing = api_client.post(
        "/ask",
        json={"session_id": session_id, "question": "How many leave days?"},
    )
    assert r_missing.status_code == 503
    assert "Traceback" not in r_missing.text

    # Upstream Anthropic API failure
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    class _FailingMessages:
        def create(self, **kwargs) -> None:
            raise anthropic.APIConnectionError(
                request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")
            )

    monkeypatch.setattr(
        "app.answer.Anthropic",
        lambda api_key=None: SimpleNamespace(messages=_FailingMessages()),
    )
    r_upstream = api_client.post(
        "/ask",
        json={"session_id": session_id, "question": "How many leave days?"},
    )
    assert r_upstream.status_code == 503
    assert "Traceback" not in r_upstream.text


def test_unexpected_error_returns_500_without_stack_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unexpected server errors return 500 with a generic safe message."""
    db_url = f"sqlite:///{(tmp_path / 'err.db').as_posix()}"
    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("JWT_SECRET", TEST_JWT_SECRET)
    configure_worker(connection=fakeredis.FakeRedis(), is_async=False)
    init_db(db_url)

    try:
        with TestClient(app, raise_server_exceptions=False) as err_client:
            err_client.headers.update(_auth_headers(err_client, "err@example.com"))
            session_id = err_client.post("/sessions").json()["session_id"]
            monkeypatch.setattr(
                "app.main.ask",
                lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("secret internal bug")),
            )
            resp = err_client.post(
                "/ask",
                json={"session_id": session_id, "question": "Trigger unexpected error"},
            )
    finally:
        configure_worker(connection=None, is_async=None)

    assert resp.status_code == 500
    assert resp.json() == {"detail": "An unexpected internal server error occurred."}
    assert "secret internal bug" not in resp.text
    assert "Traceback" not in resp.text


def test_phase7_cors_session_rename_pdf_file_reindex_settings_and_clear(
    api_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Phase 7 frontend integration endpoints: CORS, rename, file, reindex, settings, eval, clear."""
    # CORS header check for frontend origin
    cors_resp = api_client.get("/health", headers={"Origin": "http://localhost:3000"})
    assert cors_resp.status_code == 200
    assert cors_resp.headers.get("access-control-allow-origin") == "http://localhost:3000"

    # Session create & rename
    sess_id = api_client.post("/sessions").json()["session_id"]
    rename_resp = api_client.patch(
        f"/sessions/{sess_id}",
        json={"title": "Annual Leave Policy"},
    )
    assert rename_resp.status_code == 200
    assert rename_resp.json()["title"] == "Annual Leave Policy"
    assert api_client.get(f"/sessions/{sess_id}").json()["title"] == "Annual Leave Policy"

    # Upload PDF, view inline PDF file, and re-index
    pdf_bytes = _make_pdf_bytes(["Leave policy gives 20 days of annual leave."])
    doc_id = api_client.post(
        "/documents",
        files={"file": ("Leave.pdf", pdf_bytes, "application/pdf")},
    ).json()["doc_id"]

    file_resp = api_client.get(f"/documents/{doc_id}/file")
    assert file_resp.status_code == 200
    assert file_resp.headers["content-type"].startswith("application/pdf")

    reindex_resp = api_client.post(f"/documents/{doc_id}/reindex")
    assert reindex_resp.status_code == 200
    assert reindex_resp.json()["status"] == "ready"

    # Ask returns token & best_score metadata for UI footer
    ask_data = api_client.post(
        "/ask",
        json={"session_id": sess_id, "question": "How many annual leave days?"},
    ).json()
    assert ask_data["total_tokens"] == 540
    assert "best_score" in ask_data

    # Settings GET and PUT
    cfg = api_client.get("/settings").json()
    assert cfg["top_k"] == 5
    updated_cfg = api_client.put(
        "/settings",
        json={"top_k": 3, "score_threshold": 0.4, "chunk_size_tokens": 300, "show_metadata": False},
    ).json()
    assert updated_cfg["top_k"] == 3
    assert updated_cfg["score_threshold"] == pytest.approx(0.4)
    assert updated_cfg["chunk_size_tokens"] == 300
    assert updated_cfg["show_metadata"] is False

    # Evaluation GET (empty state)
    monkeypatch.setenv("EVAL_RESULTS_DIR", str(tmp_path / "no_eval"))
    eval_empty = api_client.get("/evaluation").json()
    assert eval_empty["has_results"] is False

    # Clear all data
    clear_resp = api_client.post("/data/clear")
    assert clear_resp.status_code == 200
    assert clear_resp.json() == {"cleared": True}
    assert api_client.get("/documents").json() == []


def test_frontend_files_present_and_wired_to_api() -> None:
    """Ensure all 8 Stitch screens and client API adapter exist without hardcoded sample rows."""
    root = Path(__file__).resolve().parent.parent / "frontend"
    expected_screens = [
        "index.html",
        "assets/api.js",
        "assets/app.js",
        "chat-desktop/ChatDesktop.html",
        "documents-desktop/DocumentsDesktop.html",
        "evaluation-desktop/EvaluationDesktop.html",
        "settings-desktop/SettingsDesktop.html",
        "chat-mobile/ChatMobile.html",
        "documents-mobile/DocumentsMobile.html",
        "evaluation-mobile/EvaluationMobile.html",
        "settings-mobile/SettingsMobile.html",
    ]
    for rel in expected_screens:
        path = root / rel
        assert path.is_file(), f"Missing frontend file: {rel}"
        if rel.endswith(".html") and rel != "index.html":
            text = path.read_text(encoding="utf-8")
            assert "../assets/api.js" in text
            assert "../assets/app.js" in text
