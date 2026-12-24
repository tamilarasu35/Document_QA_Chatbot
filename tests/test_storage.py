"""Tests for Phase 2 embeddings, ChromaDB storage, SQLite schema, and document indexing."""

from pathlib import Path
from types import SimpleNamespace

import httpx
import pymupdf
import pytest
from sqlalchemy import func, inspect, select

from app.db import (
    Chunk,
    Document,
    Page,
    delete_documents_by_file_name,
    get_session,
    init_db,
)
from app.embeddings import embed_texts
from app.ingest import delete_document, index_document
from app.vector_store import add_chunks, delete_by_file_name, query


def _create_sample_pdf(path: Path, page_texts: list[str]) -> Path:
    """Create a multi-page PDF at path for storage tests."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(72, 72, 520, 750), text)
    doc.save(str(path))
    doc.close()
    return path


def _fake_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic local fake embedding function based on keyword buckets."""
    vectors: list[list[float]] = []
    for text in texts:
        lower = text.lower()
        vectors.append(
            [
                float(lower.count("leave") + lower.count("vacation") + 0.1),
                float(lower.count("refund") + lower.count("invoice") + 0.1),
                float(lower.count("security") + lower.count("password") + 0.1),
                float((len(text) % 10) + 1) * 0.05,
            ]
        )
    return vectors


@pytest.fixture
def isolated_storage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[str, Path]:
    """Configure temporary SQLite DB and Chroma directory for each test."""
    db_url = f"sqlite:///{(tmp_path / 'app.db').as_posix()}"
    chroma_dir = tmp_path / "chroma"
    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("CHROMA_DIR", str(chroma_dir))
    monkeypatch.setenv("CHROMA_COLLECTION", "docs")
    init_db(db_url)
    return db_url, chroma_dir


def test_db_schema_creates_all_expected_tables(isolated_storage: tuple[str, Path]) -> None:
    """Verify init_db creates all 7 required SQLite tables."""
    db_url, _ = isolated_storage
    engine = init_db(db_url)
    tables = set(inspect(engine).get_table_names())
    assert {
        "documents",
        "pages",
        "chunks",
        "chat_sessions",
        "messages",
        "query_logs",
        "retrievals",
    }.issubset(tables)


def test_add_chunks_and_query_returns_expected_file_and_page(
    isolated_storage: tuple[str, Path],
) -> None:
    """Adding chunks then querying returns matching file_name, page_number, and distance."""
    chunks = [
        {
            "chunk_id": "policy.pdf_p1_c0",
            "file_name": "policy.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "text": "Employees receive 20 days of paid leave and vacation each year.",
        },
        {
            "chunk_id": "policy.pdf_p2_c0",
            "file_name": "policy.pdf",
            "page_number": 2,
            "chunk_index": 0,
            "text": "Refund requests require an original invoice within 30 days.",
        },
    ]
    vectors = _fake_embed([c["text"] for c in chunks])
    add_chunks(chunks, vectors)

    q_vec = _fake_embed(["How many days of vacation leave do we get?"])[0]
    results = query(q_vec, k=2)
    assert len(results) == 2
    assert results[0]["file_name"] == "policy.pdf"
    assert results[0]["page_number"] == 1
    assert "leave" in results[0]["text"].lower()
    assert isinstance(results[0]["distance"], float)


def test_query_with_file_name_filter_returns_only_that_file(
    isolated_storage: tuple[str, Path],
) -> None:
    """Querying with file_name restricts results strictly to that file."""
    chunks = [
        {
            "chunk_id": "alpha.pdf_p1_c0",
            "file_name": "alpha.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "text": "Alpha leave policy covers paid vacation.",
        },
        {
            "chunk_id": "beta.pdf_p3_c0",
            "file_name": "beta.pdf",
            "page_number": 3,
            "chunk_index": 0,
            "text": "Beta leave policy covers sick leave and vacation.",
        },
    ]
    add_chunks(chunks, _fake_embed([c["text"] for c in chunks]))

    q_vec = _fake_embed(["vacation leave"])[0]
    filtered = query(q_vec, k=5, file_name="beta.pdf")
    assert len(filtered) == 1
    assert filtered[0]["file_name"] == "beta.pdf"
    assert filtered[0]["page_number"] == 3


def test_delete_by_file_name_removes_vectors_and_db_rows(
    isolated_storage: tuple[str, Path], tmp_path: Path
) -> None:
    """Deleting a file removes its Chroma vectors and SQLite document/page/chunk rows."""
    db_url, _ = isolated_storage
    pdf_a = _create_sample_pdf(tmp_path / "leave.pdf", ["Leave policy page one."])
    pdf_b = _create_sample_pdf(tmp_path / "refund.pdf", ["Refund policy page one."])

    doc_a = index_document(pdf_a, "leave.pdf", embed_fn=_fake_embed)
    doc_b = index_document(pdf_b, "refund.pdf", embed_fn=_fake_embed)
    assert doc_a["status"] == "ready"
    assert doc_b["status"] == "ready"

    removed = delete_document("leave.pdf")
    assert removed["vectors_deleted"] >= 1
    assert removed["documents_deleted"] == 1

    # Direct vector_store.delete_by_file_name and DB helper also work cleanly
    assert delete_by_file_name("leave.pdf") == 0
    assert delete_documents_by_file_name("leave.pdf") == 0

    q_vec = _fake_embed(["leave"])[0]
    remaining_hits = query(q_vec, k=5)
    assert all(hit["file_name"] != "leave.pdf" for hit in remaining_hits)
    assert any(hit["file_name"] == "refund.pdf" for hit in remaining_hits)

    with get_session(db_url) as session:
        assert session.scalar(select(func.count(Document.doc_id))) == 1
        assert session.scalar(select(func.count(Page.page_id))) == 1
        assert session.scalar(select(func.count(Chunk.chunk_id))) == 1


def test_duplicate_file_returns_existing_doc_and_creates_no_new_chunks(
    isolated_storage: tuple[str, Path], tmp_path: Path
) -> None:
    """Re-indexing an identical PDF returns the existing doc without duplicating chunks."""
    db_url, _ = isolated_storage
    pdf_path = _create_sample_pdf(tmp_path / "handbook.pdf", ["Employee handbook page 1."])

    first = index_document(pdf_path, "handbook.pdf", embed_fn=_fake_embed)
    assert first["status"] == "ready"
    assert first["duplicate"] is False

    second = index_document(pdf_path, "handbook_copy.pdf", embed_fn=_fake_embed)
    assert second["duplicate"] is True
    assert second["doc_id"] == first["doc_id"]
    assert second["sha256"] == first["sha256"]

    with get_session(db_url) as session:
        assert session.scalar(select(func.count(Document.doc_id))) == 1
        assert session.scalar(select(func.count(Chunk.chunk_id))) == first["chunk_count"]


def test_failing_embedding_call_sets_status_failed(
    isolated_storage: tuple[str, Path], tmp_path: Path
) -> None:
    """If embedding fails during indexing, Document status is set to 'failed' with reason."""
    db_url, _ = isolated_storage
    pdf_path = _create_sample_pdf(tmp_path / "broken.pdf", ["Some valid PDF text."])

    def _failing_embed(_texts: list[str]) -> list[list[float]]:
        raise RuntimeError("Simulated embedding API outage")

    result = index_document(pdf_path, "broken.pdf", embed_fn=_failing_embed)
    assert result["status"] == "failed"
    assert "Simulated embedding API outage" in (result["error_message"] or "")

    with get_session(db_url) as session:
        doc = session.get(Document, result["doc_id"])
        assert doc is not None
        assert doc.status == "failed"
        assert "Simulated embedding API outage" in (doc.error_message or "")
        assert session.scalar(select(func.count(Chunk.chunk_id))) == 0


def test_embed_texts_batches_and_retries_with_mock_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """embed_texts batches in groups of 100 and retries up to 3 times on transient errors."""
    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    calls: list[int] = []
    sleeps: list[float] = []

    class _FakeEmbeddingsAPI:
        def create(self, model: str, input: list[str]) -> SimpleNamespace:
            calls.append(len(input))
            if len(calls) == 1:
                raise RuntimeError("Transient rate limit")
            return SimpleNamespace(
                data=[SimpleNamespace(embedding=[float(i), 1.0]) for i, _ in enumerate(input)]
            )

    fake_client = SimpleNamespace(embeddings=_FakeEmbeddingsAPI())
    texts = [f"chunk {i}" for i in range(105)]

    vectors = embed_texts(texts, client=fake_client, sleep_fn=sleeps.append)
    assert len(vectors) == 105
    # First batch of 100 failed once then succeeded (100, 100), second batch of 5 succeeded (5)
    assert calls == [100, 100, 5]
    assert sleeps == [1.0]


def test_embed_texts_gemini_provider_batches_with_mock_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """embed_texts supports EMBEDDING_PROVIDER=gemini with batchEmbedContents."""
    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")
    monkeypatch.setenv("EMBEDDING_MODEL", "gemini-embedding-001")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    seen_urls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "embeddings": [
                    {"values": [0.1, 0.2, 0.3]},
                    {"values": [0.4, 0.5, 0.6]},
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_handler)) as mock_http:
        vectors = embed_texts(["hello", "world"], client=mock_http)

    assert len(vectors) == 2
    assert vectors[0] == [0.1, 0.2, 0.3]
    assert "gemini-embedding-001:batchEmbedContents" in seen_urls[0]
