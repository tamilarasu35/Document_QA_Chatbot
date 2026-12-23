"""Tests for Phase 1 PDF validation, page extraction, and per-page chunking."""

from pathlib import Path

import pymupdf
import pytest

from app.ingest import (
    CorruptPdfError,
    EncryptedPdfError,
    FileTooLargeError,
    NotPdfError,
    chunk_pages,
    extract_pages,
    file_sha256,
    validate_pdf,
)


def _create_sample_pdf(path: Path, page_texts: list[str]) -> Path:
    """Create a multi-page PDF at path with one text block per entry in page_texts."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(72, 72, 520, 750), text)
    doc.save(str(path))
    doc.close()
    return path


def test_extract_pages_three_page_pdf(tmp_path: Path) -> None:
    """Create a 3-page sample PDF and verify 1-based page numbers and extracted text."""
    pdf_path = _create_sample_pdf(
        tmp_path / "sample.pdf",
        [
            "Page one policy overview.",
            "Page two vacation rules.",
            "Page three expense guidelines.",
        ],
    )

    pages = extract_pages(pdf_path, "sample.pdf")
    assert len(pages) == 3
    assert [p["page_number"] for p in pages] == [1, 2, 3]
    assert all(p["file_name"] == "sample.pdf" for p in pages)
    assert "Page one policy overview." in pages[0]["text"]
    assert "Page two vacation rules." in pages[1]["text"]
    assert "Page three expense guidelines." in pages[2]["text"]
    assert all(p["needs_ocr"] is False for p in pages)
    assert all(p["char_count"] == len(p["text"]) for p in pages)


def test_blank_page_needs_ocr_and_produces_no_chunks(tmp_path: Path) -> None:
    """A blank page is flagged needs_ocr=True and produces zero chunks."""
    pdf_path = _create_sample_pdf(
        tmp_path / "with_blank.pdf",
        [
            "First page has real text.",
            "",
            "Third page also has text.",
        ],
    )

    pages = extract_pages(pdf_path, "with_blank.pdf")
    assert pages[0]["needs_ocr"] is False
    assert pages[1]["needs_ocr"] is True
    assert pages[2]["needs_ocr"] is False

    chunks = chunk_pages(pages)
    chunk_pages_nums = {c["page_number"] for c in chunks}
    assert 2 not in chunk_pages_nums
    assert chunk_pages_nums == {1, 3}


def test_chunks_never_cross_page_boundaries(tmp_path: Path) -> None:
    """Verify chunks contain text from only one page and carry exact page metadata."""
    page1_marker = "ALPHA_MARKER " * 40
    page2_marker = "BETA_MARKER " * 40
    pdf_path = _create_sample_pdf(tmp_path / "boundary.pdf", [page1_marker, page2_marker])

    pages = extract_pages(pdf_path, "boundary.pdf")
    chunks = chunk_pages(pages, chunk_size=200, chunk_overlap=40)

    p1_chunks = [c for c in chunks if c["page_number"] == 1]
    p2_chunks = [c for c in chunks if c["page_number"] == 2]
    assert len(p1_chunks) > 1
    assert len(p2_chunks) > 1
    assert all("BETA_MARKER" not in c["text"] for c in p1_chunks)
    assert all("ALPHA_MARKER" not in c["text"] for c in p2_chunks)
    assert p1_chunks[0]["chunk_id"] == "boundary.pdf_p1_c0"
    assert p2_chunks[0]["chunk_id"] == "boundary.pdf_p2_c0"


def test_consecutive_chunks_share_overlap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Consecutive chunks on the same page share overlapping text."""
    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    monkeypatch.setenv("CHUNK_SIZE", "200")
    monkeypatch.setenv("CHUNK_OVERLAP", "80")

    long_paragraph = " ".join(f"word{i:03d}" for i in range(80))
    pdf_path = _create_sample_pdf(tmp_path / "overlap.pdf", [long_paragraph])

    pages = extract_pages(pdf_path, "overlap.pdf")
    chunks = chunk_pages(pages)

    assert len(chunks) >= 2
    first_words = set(chunks[0]["text"].split())
    second_words = set(chunks[1]["text"].split())
    assert len(first_words & second_words) > 0
    assert chunks[0]["char_start"] < chunks[1]["char_start"] < chunks[0]["char_end"]


def test_txt_renamed_to_pdf_raises_not_pdf_error(tmp_path: Path) -> None:
    """A plain text file renamed with a .pdf extension raises NotPdfError."""
    fake_pdf = tmp_path / "fake.pdf"
    fake_pdf.write_text("This is plain text, not a PDF.", encoding="utf-8")

    with pytest.raises(NotPdfError):
        validate_pdf(fake_pdf, fake_pdf.stat().st_size)


def test_oversized_file_raises_file_too_large_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file exceeding MAX_UPLOAD_MB raises FileTooLargeError."""
    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")

    pdf_path = _create_sample_pdf(tmp_path / "large.pdf", ["Small content."])
    oversized_bytes = 2 * 1024 * 1024

    with pytest.raises(FileTooLargeError):
        validate_pdf(pdf_path, oversized_bytes)


def test_corrupt_and_encrypted_pdf_and_sha256(tmp_path: Path) -> None:
    """Verify CorruptPdfError, EncryptedPdfError, and file_sha256 determinism."""
    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4\ncorrupted-binary-garbage")
    with pytest.raises(CorruptPdfError):
        validate_pdf(corrupt_pdf, corrupt_pdf.stat().st_size)

    src_pdf = _create_sample_pdf(tmp_path / "plain.pdf", ["Secret text."])
    encrypted_pdf = tmp_path / "encrypted.pdf"
    with pymupdf.open(str(src_pdf)) as doc:
        doc.save(
            str(encrypted_pdf),
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw="owner123",
            user_pw="user123",
        )
    with pytest.raises(EncryptedPdfError):
        validate_pdf(encrypted_pdf, encrypted_pdf.stat().st_size)

    digest_a = file_sha256(src_pdf)
    digest_b = file_sha256(src_pdf)
    assert len(digest_a) == 64
    assert digest_a == digest_b
