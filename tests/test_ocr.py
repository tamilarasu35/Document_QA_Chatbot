"""Tests for Phase 10 scanned PDF OCR, confidence checks, image storage, and DB migration."""

import sqlite3
from pathlib import Path

import fakeredis
import pymupdf
import pytesseract
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from sqlalchemy import inspect, select

from app.db import Chunk, Document, Page, get_session, init_db
from app.ingest import index_document
from app.main import _runtime_overrides, app
from app.ocr import (
    OcrUnavailableError,
    is_tesseract_available,
    ocr_page,
    render_page_image,
)
from app.worker import configure_worker

TEST_JWT_SECRET = "ocr-test-jwt-secret-key-at-least-32-chars!"


def _make_pdf(path: Path, page_texts: list[str]) -> Path:
    """Create a PDF at path with one page per entry (empty string creates a blank/scanned page)."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(72, 72, 520, 750), text)
    doc.save(str(path))
    doc.close()
    return path


def _fake_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic local fake embeddings for offline OCR ingestion tests."""
    return [[float(len(t) % 10 + 1), float(t.lower().count("invoice") + 0.1), 0.2] for t in texts]


@pytest.fixture
def ocr_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, Path, Path]:
    """Configure isolated DB, Chroma, upload, and page_images paths."""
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
    monkeypatch.setenv("OCR_ENABLED", "true")
    monkeypatch.setenv("OCR_LANGS", "eng+tam")
    monkeypatch.setenv("OCR_DPI", "150")
    monkeypatch.setenv("OCR_MIN_CONFIDENCE", "60")
    init_db(db_url)
    return db_url, chroma_dir, page_images_dir


def test_ocr_page_grayscale_and_mean_confidence_filtering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ocr_page converts images to grayscale and ignores -1 conf and empty text entries."""
    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    seen: dict[str, object] = {}

    def _fake_image_to_data(image: Image.Image, lang: str, output_type: object) -> dict:
        seen["mode"] = image.mode
        seen["lang"] = lang
        return {
            "text": ["", "Invoice", "   ", "2026", "noise"],
            "conf": ["-1", "90", "80", "70", "-1"],
            "block_num": [1, 1, 1, 1, 1],
            "par_num": [1, 1, 1, 1, 1],
            "line_num": [1, 1, 1, 1, 2],
        }

    monkeypatch.setattr("app.ocr.pytesseract.image_to_data", _fake_image_to_data)

    rgb_img = Image.new("RGB", (120, 40), color="white")
    text, mean_conf = ocr_page(rgb_img, langs="eng+tam")

    assert seen["mode"] == "L"
    assert seen["lang"] == "eng+tam"
    assert "Invoice 2026" in text
    assert mean_conf == pytest.approx(80.0)


def test_ocr_page_raises_ocr_unavailable_on_missing_binary_or_lang(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing tesseract binary or language pack raises OcrUnavailableError."""
    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    img = Image.new("RGB", (60, 20), color="white")

    def _raise_not_found(*_args, **_kwargs):
        raise pytesseract.TesseractNotFoundError()

    monkeypatch.setattr("app.ocr.pytesseract.image_to_data", _raise_not_found)
    with pytest.raises(OcrUnavailableError):
        ocr_page(img, langs="eng+tam")

    def _raise_lang_error(*_args, **_kwargs):
        raise pytesseract.TesseractError(1, "Error opening data file tam.traineddata")

    monkeypatch.setattr("app.ocr.pytesseract.image_to_data", _raise_lang_error)
    with pytest.raises(OcrUnavailableError):
        ocr_page(img, langs="eng+tam")


def test_scanned_page_gets_ocr_chunks_and_page_image_written(
    ocr_env: tuple[str, Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scanned page gets OCR'd via pytesseract, chunked with correct page_number, and saved as PNG."""
    db_url, _chroma_dir, page_images_dir = ocr_env
    pdf_path = _make_pdf(tmp_path / "mixed.pdf", ["Native text page 1.", ""])

    def _fake_image_to_data(image: Image.Image, lang: str, output_type: object) -> dict:
        assert image.mode == "L"
        return {
            "text": ["Scanned", "policy", "details", "on", "page", "two."],
            "conf": ["88", "92", "84", "90", "86", "94"],
        }

    monkeypatch.setattr("app.ocr.pytesseract.image_to_data", _fake_image_to_data)

    result = index_document(pdf_path, "mixed.pdf", embed_fn=_fake_embed)
    assert result["status"] == "ready"
    assert result["ocr_pages_count"] == 1
    assert result["low_confidence_pages_count"] == 0

    doc_id = result["doc_id"]
    expected_img = page_images_dir / doc_id / "2.png"
    assert expected_img.is_file()
    assert not (page_images_dir / doc_id / "1.png").exists()

    with get_session(db_url) as session:
        pages = session.scalars(
            select(Page).where(Page.doc_id == doc_id).order_by(Page.page_number)
        ).all()
        assert len(pages) == 2
        assert pages[0].needs_ocr is False
        assert pages[0].ocr_used is False
        assert pages[1].needs_ocr is True
        assert pages[1].ocr_used is True
        assert pages[1].ocr_confidence == pytest.approx(89.0)
        assert pages[1].low_confidence is False

        p2_chunks = session.scalars(
            select(Chunk).where(Chunk.doc_id == doc_id, Chunk.page_id == pages[1].page_id)
        ).all()
        assert len(p2_chunks) == 1
        assert p2_chunks[0].chunk_id.startswith("mixed.pdf_p2_")
        assert "Scanned policy details" in p2_chunks[0].text


def test_low_confidence_ocr_sets_flag_and_counts_in_get_documents(
    ocr_env: tuple[str, Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mean confidence below OCR_MIN_CONFIDENCE sets low_confidence=True and surfaces in GET /documents."""
    db_url, _chroma_dir, _page_images_dir = ocr_env
    pdf_path = _make_pdf(tmp_path / "blurry.pdf", ["", ""])

    calls = iter(
        [
            {"text": ["Blurry", "text"], "conf": ["40", "50"]},  # mean 45 < 60
            {"text": ["Clear", "text"], "conf": ["80", "90"]},   # mean 85 >= 60
        ]
    )
    monkeypatch.setattr("app.ocr.pytesseract.image_to_data", lambda *_a, **_kw: next(calls))
    monkeypatch.setattr("app.embeddings.embed_texts", _fake_embed)

    result = index_document(pdf_path, "blurry.pdf", embed_fn=_fake_embed)
    assert result["status"] == "ready"
    assert result["ocr_pages_count"] == 2
    assert result["low_confidence_pages_count"] == 1

    with get_session(db_url) as session:
        pages = session.scalars(
            select(Page).where(Page.doc_id == result["doc_id"]).order_by(Page.page_number)
        ).all()
        assert pages[0].low_confidence is True
        assert pages[0].ocr_confidence == pytest.approx(45.0)
        assert pages[1].low_confidence is False
        assert pages[1].ocr_confidence == pytest.approx(85.0)

    monkeypatch.setenv("JWT_SECRET", TEST_JWT_SECRET)
    configure_worker(connection=fakeredis.FakeRedis(), is_async=False)
    _runtime_overrides.clear()
    try:
        with TestClient(app) as client:
            reg = client.post("/auth/register", json={"email": "ocr@example.com", "password": "password123"})
            uid = reg.json()["user_id"]
            token = client.post(
                "/auth/login", json={"email": "ocr@example.com", "password": "password123"}
            ).json()["access_token"]
            with get_session(db_url) as session:
                doc = session.get(Document, result["doc_id"])
                if doc is not None:
                    doc.user_id = uid
            docs_resp = client.get("/documents", headers={"Authorization": f"Bearer {token}"})
            assert docs_resp.status_code == 200
            docs = docs_resp.json()
            assert len(docs) == 1
            assert docs[0]["ocr_pages_count"] == 2
            assert docs[0]["low_confidence_pages_count"] == 1
    finally:
        configure_worker(connection=None, is_async=None)


def test_ocr_disabled_leaves_scanned_page_skipped(
    ocr_env: tuple[str, Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When OCR_ENABLED=false, scanned pages are skipped and no OCR images are written."""
    db_url, _chroma_dir, page_images_dir = ocr_env
    monkeypatch.setenv("OCR_ENABLED", "false")
    pdf_path = _make_pdf(tmp_path / "disabled.pdf", ["Native text.", ""])

    called = False

    def _should_not_run(*_args, **_kwargs):
        nonlocal called
        called = True
        return {"text": ["ShouldNotRun"], "conf": ["99"]}

    monkeypatch.setattr("app.ocr.pytesseract.image_to_data", _should_not_run)

    result = index_document(pdf_path, "disabled.pdf", embed_fn=_fake_embed)
    assert result["status"] == "ready"
    assert result["ocr_pages_count"] == 0
    assert called is False
    assert not (page_images_dir / result["doc_id"]).exists()

    with get_session(db_url) as session:
        pages = session.scalars(
            select(Page).where(Page.doc_id == result["doc_id"]).order_by(Page.page_number)
        ).all()
        assert pages[1].needs_ocr is True
        assert pages[1].ocr_used is False
        assert "disabled" in (pages[1].ocr_error or "").lower()
        p2_chunks = session.scalars(
            select(Chunk).where(Chunk.page_id == pages[1].page_id)
        ).all()
        assert p2_chunks == []


def test_ocr_unavailable_error_keeps_doc_ready_and_stores_reason(
    ocr_env: tuple[str, Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When Tesseract is unavailable, document status stays 'ready', page is skipped, and reason is stored."""
    db_url, _chroma_dir, page_images_dir = ocr_env
    pdf_path = _make_pdf(tmp_path / "scan_only.pdf", [""])

    def _raise_missing(*_args, **_kwargs):
        raise pytesseract.TesseractNotFoundError()

    monkeypatch.setattr("app.ocr.pytesseract.image_to_data", _raise_missing)

    result = index_document(pdf_path, "scan_only.pdf", embed_fn=_fake_embed)
    assert result["status"] == "ready"
    assert result["chunk_count"] == 0
    assert result["ocr_pages_count"] == 0
    assert (page_images_dir / result["doc_id"] / "1.png").is_file()

    with get_session(db_url) as session:
        doc = session.get(Document, result["doc_id"])
        assert doc is not None
        assert doc.status == "ready"
        assert doc.error_message and "tesseract" in doc.error_message.lower()

        page = session.scalar(select(Page).where(Page.doc_id == result["doc_id"]))
        assert page is not None
        assert page.needs_ocr is True
        assert page.ocr_used is False
        assert page.ocr_error and "tesseract" in page.ocr_error.lower()


def test_init_db_migrates_existing_pages_table_columns(tmp_path: Path) -> None:
    """init_db() adds missing OCR columns to an existing pre-Phase-10 SQLite pages table."""
    db_file = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_file)
    conn.execute(
        """
        CREATE TABLE pages (
            page_id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id TEXT NOT NULL,
            page_number INTEGER NOT NULL,
            char_count INTEGER NOT NULL,
            needs_ocr BOOLEAN NOT NULL DEFAULT 0
        )
        """
    )
    conn.commit()
    conn.close()

    engine = init_db(f"sqlite:///{db_file.as_posix()}")
    cols = {col["name"] for col in inspect(engine).get_columns("pages")}
    assert {"ocr_used", "ocr_confidence", "low_confidence", "ocr_error"}.issubset(cols)


def test_render_page_image_uses_pymupdf_and_returns_pil_image(tmp_path: Path) -> None:
    """render_page_image returns a non-empty RGB PIL Image at the requested DPI."""
    pdf_path = _make_pdf(tmp_path / "render.pdf", ["Sample PDF content"])
    img = render_page_image(pdf_path, page_number=1, dpi=144)
    assert isinstance(img, Image.Image)
    assert img.mode == "RGB"
    assert img.width > 0 and img.height > 0


@pytest.mark.skipif(
    not is_tesseract_available("eng"),
    reason="Tesseract binary or 'eng' language pack is not installed",
)
def test_optional_live_tesseract_ocr_invoice_2026(monkeypatch: pytest.MonkeyPatch) -> None:
    """Optional integration test with real Tesseract binary when available."""
    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    img = Image.new("RGB", (400, 120), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((24, 40), "Invoice 2026", fill="black")

    text, mean_conf = ocr_page(img, langs="eng")
    assert "Invoice" in text
    assert mean_conf >= 0.0
