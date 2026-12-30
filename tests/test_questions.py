"""Tests for Phase 22 study question generation, verification, validation, and isolation."""

import json
from pathlib import Path
from types import SimpleNamespace

import fakeredis
import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.db import GeneratedQuestion, User, get_session, init_db
from app.ingest import index_document
from app.main import _runtime_overrides, app
from app.questions import QuestionGenerationError, generate_questions
from app.worker import configure_worker

TEST_SECRET = "questions-test-jwt-secret-key-32-chars-min!"


def _make_pdf(path: Path, page_texts: list[str]) -> Path:
    """Create a multi-page PDF at path for offline question-generation tests."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 780), text)
    doc.save(str(path))
    doc.close()
    return path


def _fake_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic fake embeddings for offline tests."""
    return [[1.0, 0.2, 0.1] for _ in texts]


def _make_fake_claude(replies: list[str]):
    """Build a mock Anthropic client recording every messages.create call."""
    calls: list[dict] = []
    queue = list(replies)

    class _FakeMessages:
        def create(self, **kwargs):
            calls.append(kwargs)
            reply = queue.pop(0) if queue else "[]"
            return SimpleNamespace(
                content=[SimpleNamespace(text=reply)],
                usage=SimpleNamespace(input_tokens=300, output_tokens=150),
            )

    return SimpleNamespace(messages=_FakeMessages()), calls


def _create_user(db_url: str, email: str) -> str:
    """Insert a user row directly for unit tests."""
    with get_session(db_url) as session:
        user = User(email=email, password_hash="unused")
        session.add(user)
        session.flush()
        return user.user_id


@pytest.fixture
def q_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, Path]:
    """Configure isolated DB, Chroma, upload, and page_images directories."""
    db_url = f"sqlite:///{(tmp_path / 'app.db').as_posix()}"
    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("PAGE_IMAGES_DIR", str(tmp_path / "page_images"))
    monkeypatch.setenv("OCR_ENABLED", "false")
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("MODEL_NAME", "claude-test-model")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("JWT_SECRET", TEST_SECRET)
    init_db(db_url)
    return db_url, tmp_path


def test_valid_json_saves_five_questions(q_env: tuple[str, Path]) -> None:
    """Valid JSON returning 5 grounded questions persists all 5 in generated_questions."""
    db_url, tmp_path = q_env
    uid = _create_user(db_url, "q5@example.com")
    pdf_path = _make_pdf(
        tmp_path / "guide.pdf",
        [
            "DocQA enables PDF ingestion, page chunking, semantic retrieval, and grounded citations.",
            "Hybrid search merges BM25 keyword rankings with vector similarity using reciprocal rank fusion.",
        ],
    )
    doc = index_document(pdf_path, "guide.pdf", embed_fn=_fake_embed, user_id=uid)

    payload = [
        {
            "question": f"Study question {i}?",
            "answer": (
                "DocQA enables PDF ingestion chunking semantic retrieval grounded citations."
                if i <= 3
                else "Hybrid search merges BM25 keyword rankings vector similarity reciprocal fusion."
            ),
            "cite_page": 1 if i <= 3 else 2,
            "file_name": "guide.pdf",
            "difficulty": "medium",
        }
        for i in range(1, 6)
    ]
    fake_llm, calls = _make_fake_claude([json.dumps(payload)])

    res = generate_questions(doc["doc_id"], uid, count=5, difficulty="medium", client=fake_llm)

    assert len(calls) == 1
    assert len(res["questions"]) == 5
    assert res["dropped_count"] == 0
    assert res["cost_usd"] > 0.0

    with get_session(db_url) as session:
        rows = session.scalars(
            select(GeneratedQuestion).where(GeneratedQuestion.set_id == res["set_id"])
        ).all()
        assert len(rows) == 5


def test_invalid_json_retries_once_and_succeeds(q_env: tuple[str, Path]) -> None:
    """Invalid JSON on attempt 1 followed by valid JSON on retry succeeds."""
    db_url, tmp_path = q_env
    uid = _create_user(db_url, "retry@example.com")
    pdf_path = _make_pdf(
        tmp_path / "retry.pdf",
        ["FastAPI exposes health documents sessions ask streaming and feedback endpoints."],
    )
    doc = index_document(pdf_path, "retry.pdf", embed_fn=_fake_embed, user_id=uid)

    valid_json = json.dumps(
        [
            {
                "question": "Which endpoints does FastAPI expose?",
                "answer": "FastAPI exposes health documents sessions ask streaming feedback endpoints.",
                "cite_page": 1,
                "file_name": "retry.pdf",
                "difficulty": "easy",
            }
        ]
    )
    fake_llm, calls = _make_fake_claude(["not valid json at all {{{", valid_json])

    res = generate_questions(doc["doc_id"], uid, count=1, difficulty="easy", client=fake_llm)
    assert len(calls) == 2
    assert len(res["questions"]) == 1


def test_invalid_json_twice_raises_safe_error_and_saves_nothing(q_env: tuple[str, Path]) -> None:
    """Invalid JSON on both attempts raises QuestionGenerationError without saving DB rows."""
    db_url, tmp_path = q_env
    uid = _create_user(db_url, "bad2@example.com")
    pdf_path = _make_pdf(tmp_path / "bad.pdf", ["Some valid document content on page one."])
    doc = index_document(pdf_path, "bad.pdf", embed_fn=_fake_embed, user_id=uid)

    fake_llm, calls = _make_fake_claude(["bad json 1", "still bad json 2"])
    with pytest.raises(QuestionGenerationError):
        generate_questions(doc["doc_id"], uid, count=3, client=fake_llm)

    assert len(calls) == 2
    with get_session(db_url) as session:
        assert session.scalars(select(GeneratedQuestion)).all() == []


def test_drops_nonexistent_page_and_unsupported_answer(q_env: tuple[str, Path]) -> None:
    """Questions citing missing pages or sharing <3 meaningful words with the page are dropped."""
    db_url, tmp_path = q_env
    uid = _create_user(db_url, "verify@example.com")
    pdf_path = _make_pdf(
        tmp_path / "verify.pdf",
        ["Employees receive twenty paid vacation days and five sick leave days annually."],
    )
    doc = index_document(pdf_path, "verify.pdf", embed_fn=_fake_embed, user_id=uid)

    mixed = [
        {
            "question": "Valid question?",
            "answer": "Employees receive twenty paid vacation days annually.",
            "cite_page": 1,
            "file_name": "verify.pdf",
            "difficulty": "medium",
        },
        {
            "question": "Bad page citation?",
            "answer": "Employees receive twenty paid vacation days annually.",
            "cite_page": 99,
            "file_name": "verify.pdf",
            "difficulty": "medium",
        },
        {
            "question": "Hallucinated unsupported answer?",
            "answer": "Astronauts launch purple rockets toward Jupiter moons tomorrow.",
            "cite_page": 1,
            "file_name": "verify.pdf",
            "difficulty": "medium",
        },
    ]
    fake_llm, _calls = _make_fake_claude([json.dumps(mixed)])
    res = generate_questions(doc["doc_id"], uid, count=5, client=fake_llm)

    assert len(res["questions"]) == 1
    assert res["dropped_count"] == 2
    assert res["questions"][0]["question"] == "Valid question?"


def test_tamil_language_passed_into_prompt(q_env: tuple[str, Path]) -> None:
    """language='ta' is explicitly passed in the generation prompt."""
    db_url, tmp_path = q_env
    uid = _create_user(db_url, "ta@example.com")
    pdf_path = _make_pdf(
        tmp_path / "ta.pdf",
        ["Python FastAPI ChromaDB SQLite Streamlit RAG architecture overview."],
    )
    doc = index_document(pdf_path, "ta.pdf", embed_fn=_fake_embed, user_id=uid)

    fake_llm, calls = _make_fake_claude(["[]"])
    generate_questions(doc["doc_id"], uid, count=2, language="ta", client=fake_llm)
    assert len(calls) == 1
    prompt_content = calls[0]["messages"][0]["content"]
    assert "ta" in prompt_content.lower()
    assert "tamil" in prompt_content.lower()


def test_api_validation_and_cross_user_isolation(
    q_env: tuple[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate 422 on inverted page range and count 0/31, and 404 when User B reads User A's set."""
    _db_url, tmp_path = q_env
    monkeypatch.setattr("app.embeddings.embed_texts", _fake_embed)
    pdf_path = _make_pdf(
        tmp_path / "api_q.pdf",
        [
            "Page one covers JWT authentication bcrypt password hashing and user isolation.",
            "Page two covers RQ background worker queues and Redis job tracking.",
        ],
    )
    valid_reply = json.dumps(
        [
            {
                "question": "What does page one cover?",
                "answer": "Page one covers JWT authentication bcrypt password hashing user isolation.",
                "cite_page": 1,
                "file_name": "api_q.pdf",
                "difficulty": "medium",
            }
        ]
    )
    fake_llm, _calls = _make_fake_claude([valid_reply])
    monkeypatch.setattr("app.summarize.Anthropic", lambda api_key=None: fake_llm)

    configure_worker(connection=fakeredis.FakeRedis(), is_async=False)
    _runtime_overrides.clear()
    try:
        with TestClient(app) as client:
            client.post("/auth/register", json={"email": "qa_owner@example.com", "password": "password123"})
            tok_a = client.post(
                "/auth/login", json={"email": "qa_owner@example.com", "password": "password123"}
            ).json()["access_token"]
            headers_a = {"Authorization": f"Bearer {tok_a}"}

            client.post("/auth/register", json={"email": "qa_other@example.com", "password": "password123"})
            tok_b = client.post(
                "/auth/login", json={"email": "qa_other@example.com", "password": "password123"}
            ).json()["access_token"]
            headers_b = {"Authorization": f"Bearer {tok_b}"}

            up = client.post(
                "/documents",
                files={"file": ("api_q.pdf", pdf_path.read_bytes(), "application/pdf")},
                headers=headers_a,
            )
            assert up.status_code == 202
            doc_id = up.json()["doc_id"]

            # 422 checks: count=0, count=31, page_start > page_end
            assert (
                client.post(f"/documents/{doc_id}/questions", json={"count": 0}, headers=headers_a).status_code
                == 422
            )
            assert (
                client.post(f"/documents/{doc_id}/questions", json={"count": 31}, headers=headers_a).status_code
                == 422
            )
            assert (
                client.post(
                    f"/documents/{doc_id}/questions",
                    json={"count": 5, "page_start": 2, "page_end": 1},
                    headers=headers_a,
                ).status_code
                == 422
            )

            # User A generates a set
            gen = client.post(
                f"/documents/{doc_id}/questions",
                json={"count": 1, "difficulty": "medium", "language": "en"},
                headers=headers_a,
            )
            assert gen.status_code == 200
            set_id = gen.json()["set_id"]

            assert len(client.get(f"/documents/{doc_id}/question-sets", headers=headers_a).json()) == 1
            assert len(client.get(f"/question-sets/{set_id}", headers=headers_a).json()["questions"]) == 1

            # User B cannot access User A's doc question sets or set_id (404)
            assert client.get(f"/documents/{doc_id}/question-sets", headers=headers_b).status_code == 404
            assert client.get(f"/question-sets/{set_id}", headers=headers_b).status_code == 404
            assert (
                client.post(
                    f"/documents/{doc_id}/questions",
                    json={"count": 1},
                    headers=headers_b,
                ).status_code
                == 404
            )
    finally:
        configure_worker(connection=None, is_async=None)
        _runtime_overrides.clear()
