"""Tests for Phase 21 whole-document summaries, map-reduce, caching, and user isolation."""

import math
from pathlib import Path
from types import SimpleNamespace

import fakeredis
import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.answer import ask
from app.db import QueryLog, Summary, User, get_session, init_db
from app.ingest import index_document
from app.main import _runtime_overrides, app
from app.summarize import summarize_documents
from app.worker import configure_worker

TEST_SECRET = "summary-test-jwt-secret-key-32-chars-min!"

_STRUCTURED_SUMMARY = (
    "## Purpose\n"
    "Explain the leave and reimbursement policies [S1].\n\n"
    "## Main topics\n"
    "Annual leave accrual, carryover limits, and expenses [S1].\n\n"
    "## Key points\n"
    "Employees earn 20 leave days per year [S1].\n\n"
    "## Conclusions\n"
    "All policies apply to full-time staff [S1]."
)


def _make_pdf(path: Path, page_texts: list[str]) -> Path:
    """Create a multi-page PDF at path for offline summarization tests."""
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
    return [[1.0, 0.1, 0.1] for _ in texts]


def _make_fake_claude(replies: list[str] | None = None, *, default_reply: str = _STRUCTURED_SUMMARY):
    """Build a mock Anthropic client counting every messages.create call."""
    calls: list[dict] = []
    queue = list(replies) if replies is not None else []

    class _FakeMessages:
        def create(self, **kwargs):
            calls.append(kwargs)
            text = queue.pop(0) if queue else default_reply
            return SimpleNamespace(
                content=[SimpleNamespace(text=text)],
                usage=SimpleNamespace(input_tokens=400, output_tokens=100),
            )

    return SimpleNamespace(messages=_FakeMessages()), calls


@pytest.fixture
def sum_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, Path]:
    """Configure isolated SQLite DB, Chroma, upload, and page_images directories."""
    db_url = f"sqlite:///{(tmp_path / 'app.db').as_posix()}"
    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("PAGE_IMAGES_DIR", str(tmp_path / "page_images"))
    monkeypatch.setenv("OCR_ENABLED", "false")
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("MODEL_NAME", "claude-test-model")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    monkeypatch.setenv("SCORE_THRESHOLD", "0.95")
    init_db(db_url)
    return db_url, tmp_path


def _create_user(db_url: str, email: str) -> str:
    """Insert a user row directly for unit tests."""
    with get_session(db_url) as session:
        user = User(email=email, password_hash="not-used-in-unit-test")
        session.add(user)
        session.flush()
        return user.user_id


def test_direct_three_page_summary_single_call_with_four_sections(
    sum_env: tuple[str, Path],
) -> None:
    """A 3-page doc below SUMMARY_DIRECT_CHAR_LIMIT uses 1 LLM call and has all 4 sections."""
    db_url, tmp_path = sum_env
    uid = _create_user(db_url, "direct@example.com")
    pdf_path = _make_pdf(
        tmp_path / "three_pages.pdf",
        [
            "Page one defines project purpose.",
            "Page two outlines main topics.",
            "Page three states conclusions.",
        ],
    )
    doc = index_document(pdf_path, "three_pages.pdf", embed_fn=_fake_embed, user_id=uid)
    fake_llm, calls = _make_fake_claude()

    result = summarize_documents([doc["doc_id"]], user_id=uid, language="en", client=fake_llm)

    assert len(calls) == 1
    assert result["refused"] is False
    assert result["route_used"] == "summarize"
    assert result["cached"] is False
    assert result["steps_used"] == 1
    assert result["batches_used"] == 1
    for section in ("Purpose", "Main topics", "Key points", "Conclusions"):
        assert section in result["summary"]
    assert result["citations"] == [
        {
            "file_name": "three_pages.pdf",
            "page_start": 1,
            "page_end": 3,
            "page_number": 1,
            "chunk_id": result["citations"][0]["chunk_id"],
        }
    ]
    assert result["cost_usd"] > 0.0


def test_map_reduce_batch_count_and_invalid_citation_dropped(
    sum_env: tuple[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Doc above SUMMARY_DIRECT_CHAR_LIMIT runs ceil(pages / batch_size) map calls + 1 reduce call."""
    db_url, tmp_path = sum_env
    uid = _create_user(db_url, "mr@example.com")
    num_pages = 10
    pages_per_batch = 4
    expected_batches = math.ceil(num_pages / pages_per_batch)  # 3

    monkeypatch.setenv("SUMMARY_DIRECT_CHAR_LIMIT", "50")
    monkeypatch.setenv("SUMMARY_PAGES_PER_BATCH", str(pages_per_batch))

    pdf_path = _make_pdf(
        tmp_path / "long.pdf",
        [f"Page {i} detailed policy content for testing map reduce." for i in range(1, num_pages + 1)],
    )
    doc = index_document(pdf_path, "long.pdf", embed_fn=_fake_embed, user_id=uid)

    reduce_text = (
        "## Purpose\nLong report overview [S1].\n"
        "## Main topics\nTopics covered [S3] [S99].\n"
        "## Key points\nImportant numbers [S1] [S99].\n"
        "## Conclusions\nFinal wrap-up [S3]."
    )
    replies = ["Batch 1 summary.", "Batch 2 summary.", "Batch 3 summary.", reduce_text]
    fake_llm, calls = _make_fake_claude(replies)

    result = summarize_documents([doc["doc_id"]], user_id=uid, language="en", client=fake_llm)

    assert len(calls) == expected_batches + 1
    assert result["batches_used"] == expected_batches
    assert result["steps_used"] == expected_batches + 1
    assert "[S99]" not in result["summary"]
    assert [(c["page_start"], c["page_end"]) for c in result["citations"]] == [
        (1, 4),
        (9, 10),
    ]


def test_summary_not_refused_when_retrieval_scores_low(
    sum_env: tuple[str, Path],
) -> None:
    """Regression: summary intent bypasses SCORE_THRESHOLD refusal even when retrieval hits score 0.05."""
    db_url, tmp_path = sum_env
    uid = _create_user(db_url, "reg@example.com")
    pdf_path = _make_pdf(tmp_path / "proj.pdf", ["Project DocQA overview and purpose."])
    index_document(pdf_path, "proj.pdf", embed_fn=_fake_embed, user_id=uid)

    fake_llm, calls = _make_fake_claude()
    result = ask(
        "summarize this document",
        user_id=uid,
        retrieve_fn=lambda *_args, **_kwargs: [
            {
                "chunk_id": "low_c0",
                "file_name": "proj.pdf",
                "page_number": 1,
                "text": "Unrelated snippet",
                "score": 0.05,
            }
        ],
        client=fake_llm,
    )

    assert result["refused"] is False
    assert result["route_used"] == "summarize"
    assert len(calls) == 1
    assert "Purpose" in result["answer"]


def test_empty_document_returns_refused_with_clear_message(
    sum_env: tuple[str, Path],
) -> None:
    """A document with zero chunks returns refused=True and a clear explanation."""
    db_url, tmp_path = sum_env
    uid = _create_user(db_url, "empty@example.com")
    pdf_path = _make_pdf(tmp_path / "blank.pdf", ["", ""])
    doc = index_document(pdf_path, "blank.pdf", embed_fn=_fake_embed, user_id=uid)

    fake_llm, calls = _make_fake_claude()
    result = summarize_documents([doc["doc_id"]], user_id=uid, language="en", client=fake_llm)

    assert result["refused"] is True
    assert "no extractable text" in result["summary"].lower()
    assert calls == []


def test_second_summary_served_from_cache_without_calling_llm(
    sum_env: tuple[str, Path],
) -> None:
    """Repeated summary request for an unchanged doc returns cached=True with 0 LLM calls."""
    db_url, tmp_path = sum_env
    uid = _create_user(db_url, "cache@example.com")
    pdf_path = _make_pdf(tmp_path / "cached.pdf", ["Policy text for caching verification."])
    doc = index_document(pdf_path, "cached.pdf", embed_fn=_fake_embed, user_id=uid)

    fake_llm, calls = _make_fake_claude()
    first = summarize_documents([doc["doc_id"]], user_id=uid, language="en", client=fake_llm)
    second = summarize_documents([doc["doc_id"]], user_id=uid, language="en", client=fake_llm)

    assert first["cached"] is False
    assert second["cached"] is True
    assert second["summary"] == first["summary"]
    assert second["citations"] == first["citations"]
    assert len(calls) == 1

    with get_session(db_url) as session:
        cached_rows = session.scalars(select(Summary)).all()
        assert len(cached_rows) == 1


def test_summary_for_user_a_never_includes_user_b_document(
    sum_env: tuple[str, Path],
) -> None:
    """Summaries for User A strictly exclude chunks belonging to User B."""
    db_url, tmp_path = sum_env
    uid_a = _create_user(db_url, "alice_sum@example.com")
    uid_b = _create_user(db_url, "bob_sum@example.com")

    pdf_a = _make_pdf(tmp_path / "a.pdf", ["Alice public handbook text."])
    pdf_b = _make_pdf(tmp_path / "b.pdf", ["BOB_TOP_SECRET_MARKER confidential text."])
    doc_a = index_document(pdf_a, "a.pdf", embed_fn=_fake_embed, user_id=uid_a)
    doc_b = index_document(pdf_b, "b.pdf", embed_fn=_fake_embed, user_id=uid_b)

    fake_llm, calls = _make_fake_claude()
    # Even if User B's doc_id is passed alongside User A's, User B must be excluded.
    result = summarize_documents(
        [doc_a["doc_id"], doc_b["doc_id"]],
        user_id=uid_a,
        language="en",
        client=fake_llm,
    )
    assert result["refused"] is False
    prompt_sent = calls[0]["messages"][0]["content"]
    assert "Alice public handbook text." in prompt_sent
    assert "BOB_TOP_SECRET_MARKER" not in prompt_sent


def test_api_ask_logs_route_used_and_returns_cached(
    sum_env: tuple[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /ask routes summaries, logs route_used/batches_used in query_logs, and returns cached."""
    db_url, tmp_path = sum_env
    monkeypatch.setenv("JWT_SECRET", TEST_SECRET)
    monkeypatch.setattr("app.embeddings.embed_texts", _fake_embed)
    fake_llm, calls = _make_fake_claude()
    monkeypatch.setattr("app.summarize.Anthropic", lambda api_key=None: fake_llm)
    monkeypatch.setattr("app.answer.Anthropic", lambda api_key=None: fake_llm)

    configure_worker(connection=fakeredis.FakeRedis(), is_async=False)
    _runtime_overrides.clear()
    try:
        with TestClient(app) as client:
            client.post("/auth/register", json={"email": "api_sum@example.com", "password": "password123"})
            token = client.post(
                "/auth/login", json={"email": "api_sum@example.com", "password": "password123"}
            ).json()["access_token"]
            client.headers.update({"Authorization": f"Bearer {token}"})

            pdf_path = _make_pdf(tmp_path / "api_doc.pdf", ["Project DocQA purpose and architecture."])
            up = client.post(
                "/documents",
                files={"file": ("api_doc.pdf", pdf_path.read_bytes(), "application/pdf")},
            )
            assert up.status_code == 202
            sid = client.post("/sessions").json()["session_id"]

            r1 = client.post("/ask", json={"session_id": sid, "question": "summarize this document"})
            assert r1.status_code == 200
            assert r1.json()["route_used"] == "summarize"
            assert r1.json()["cached"] is False
            assert r1.json()["refused"] is False
            assert len(calls) == 1

            r2 = client.post("/ask", json={"session_id": sid, "question": "summarize this document"})
            assert r2.status_code == 200
            assert r2.json()["route_used"] == "summarize"
            assert r2.json()["cached"] is True
            assert len(calls) == 1

            with get_session(db_url) as session:
                logs = session.scalars(select(QueryLog)).all()
                assert len(logs) == 2
                assert all(log.route_used == "summarize" for log in logs)
                assert logs[0].batches_used == 1
                assert logs[1].batches_used == 0
    finally:
        configure_worker(connection=None, is_async=None)
        _runtime_overrides.clear()
