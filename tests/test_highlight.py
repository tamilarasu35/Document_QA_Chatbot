"""Tests for Phase 12 highlighted PDF citation rendering and upload storage lifecycle."""

import io
from pathlib import Path

import fakeredis
import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import select

from app.db import Chunk, get_session, init_db
from app.highlight import render_highlight, render_highlight_with_status
from app.main import _runtime_overrides, app
from app.worker import configure_worker

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
TEST_JWT_SECRET = "highlight-test-jwt-secret-32-chars-min!!"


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
    """Deterministic fake embeddings for offline highlight tests."""
    return [[1.0, 0.2, 0.1] for _ in texts]


@pytest.fixture
def highlight_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[TestClient, str, Path, Path]:
    """Return a TestClient bound to temporary DB, Chroma, upload, and page_images directories."""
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
    monkeypatch.setenv("JWT_SECRET", TEST_JWT_SECRET)
    monkeypatch.setenv("OCR_ENABLED", "false")
    monkeypatch.setattr("app.embeddings.embed_texts", _fake_embed)

    configure_worker(connection=fakeredis.FakeRedis(), is_async=False)
    _runtime_overrides.clear()
    init_db(db_url)
    try:
        with TestClient(app) as client:
            client.post("/auth/register", json={"email": "hl@example.com", "password": "password123"})
            token = client.post(
                "/auth/login", json={"email": "hl@example.com", "password": "password123"}
            ).json()["access_token"]
            client.headers.update({"Authorization": f"Bearer {token}"})
            yield client, db_url, upload_dir, page_images_dir
    finally:
        configure_worker(connection=None, is_async=None)
        _runtime_overrides.clear()


def test_citation_highlight_returns_png_without_approximate_header(
    highlight_env: tuple[TestClient, str, Path, Path],
) -> None:
    """Upload PDF, verify {doc_id}.pdf stored, highlight PNG returned without X-Highlight approximate."""
    client, db_url, upload_dir, _page_images_dir = highlight_env
    pdf_bytes = _make_pdf_bytes(
        ["Full-time employees receive 20 days of paid annual leave per calendar year."]
    )

    up_resp = client.post(
        "/documents",
        files={"file": ("Policy.pdf", pdf_bytes, "application/pdf")},
    )
    assert up_resp.status_code == 202
    doc_id = up_resp.json()["doc_id"]
    stored_pdf = upload_dir / f"{doc_id}.pdf"
    assert stored_pdf.is_file()

    with get_session(db_url) as session:
        chunk = session.scalar(select(Chunk).where(Chunk.doc_id == doc_id))
        assert chunk is not None
        chunk_id = chunk.chunk_id

    img_resp = client.get(f"/citations/{chunk_id}/image")
    assert img_resp.status_code == 200
    assert img_resp.headers["content-type"] == "image/png"
    assert img_resp.content.startswith(PNG_SIGNATURE)
    assert img_resp.headers.get("file_name") == "Policy.pdf"
    assert img_resp.headers.get("page_number") == "1"
    assert "x-highlight" not in {k.lower() for k in img_resp.headers}

    # Deleting document removes {doc_id}.pdf
    del_resp = client.delete(f"/documents/{doc_id}")
    assert del_resp.status_code == 200
    assert not stored_pdf.exists()


def test_highlight_no_match_sets_approximate_header(
    highlight_env: tuple[TestClient, str, Path, Path],
) -> None:
    """When snippet text is absent from the page, render unhighlighted PNG and set X-Highlight: approximate."""
    client, db_url, _upload_dir, _page_images_dir = highlight_env
    pdf_bytes = _make_pdf_bytes(["Completely different handbook text."])

    up_resp = client.post(
        "/documents",
        files={"file": ("Other.pdf", pdf_bytes, "application/pdf")},
    )
    doc_id = up_resp.json()["doc_id"]

    with get_session(db_url) as session:
        chunk = session.scalar(select(Chunk).where(Chunk.doc_id == doc_id))
        assert chunk is not None
        chunk.text = "THIS TEXT DOES NOT EXIST ON THE PAGE AT ALL"
        chunk_id = chunk.chunk_id

    img_resp = client.get(f"/citations/{chunk_id}/image")
    assert img_resp.status_code == 200
    assert img_resp.content.startswith(PNG_SIGNATURE)
    assert img_resp.headers.get("X-Highlight") == "approximate"


def test_render_highlight_for_ocr_page_adds_banner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When an OCR page image exists, render_highlight returns it with a top banner."""
    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    page_images_dir = tmp_path / "page_images"
    doc_dir = page_images_dir / "doc-ocr"
    doc_dir.mkdir(parents=True)
    img_path = doc_dir / "1.png"
    base_img = Image.new("RGB", (320, 240), color="white")
    base_img.save(str(img_path))

    png_bytes, status = render_highlight_with_status(
        "doc-ocr",
        1,
        "Scanned text snippet",
        upload_dir=tmp_path / "uploads",
        page_images_dir=page_images_dir,
    )
    assert status == "ocr"
    assert png_bytes.startswith(PNG_SIGNATURE)
    with Image.open(io.BytesIO(png_bytes)) as rendered:
        assert rendered.height > base_img.height

    raw_bytes = render_highlight(
        "doc-ocr",
        1,
        "Scanned text snippet",
        upload_dir=tmp_path / "uploads",
        page_images_dir=page_images_dir,
    )
    assert raw_bytes.startswith(PNG_SIGNATURE)


def test_citation_image_unknown_chunk_returns_404(
    highlight_env: tuple[TestClient, str, Path, Path],
) -> None:
    """GET /citations/{chunk_id}/image returns 404 when chunk does not exist."""
    client, _db_url, _upload_dir, _page_images_dir = highlight_env
    resp = client.get("/citations/missing-chunk-id/image")
    assert resp.status_code == 404
