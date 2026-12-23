"""PDF extraction, chunking, and ingestion pipeline."""

import hashlib
from pathlib import Path
from typing import Any

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings


class PdfValidationError(Exception):
    """Base exception raised when an uploaded PDF fails validation."""


class NotPdfError(PdfValidationError):
    """Raised when a file does not start with a %PDF header."""


class FileTooLargeError(PdfValidationError):
    """Raised when a file exceeds the configured MAX_UPLOAD_MB limit."""


class CorruptPdfError(PdfValidationError):
    """Raised when a PDF file cannot be opened or parsed by PyMuPDF."""


class EncryptedPdfError(PdfValidationError):
    """Raised when a PDF file is password-protected or encrypted."""


def validate_pdf(path: str | Path, size_bytes: int) -> None:
    """Validate that a file is within size limits, starts with %PDF, and opens cleanly."""
    file_path = Path(path)
    settings = get_settings()
    max_bytes = settings.max_upload_mb * 1024 * 1024

    if size_bytes > max_bytes:
        raise FileTooLargeError(
            f"File size ({size_bytes} bytes) exceeds maximum allowed size of {settings.max_upload_mb} MB."
        )

    with file_path.open("rb") as handle:
        header = handle.read(4)

    if not header.startswith(b"%PDF"):
        raise NotPdfError("Uploaded file does not start with a valid %PDF header.")

    try:
        doc = pymupdf.open(str(file_path))
    except Exception as exc:
        raise CorruptPdfError(f"Unable to open PDF file: {exc}") from exc

    with doc:
        if doc.needs_pass or doc.is_encrypted:
            raise EncryptedPdfError("Encrypted or password-protected PDFs are not supported.")
        if doc.page_count == 0:
            raise CorruptPdfError("PDF document contains no pages.")


def file_sha256(path: str | Path) -> str:
    """Return the hex-encoded SHA-256 hash of a file."""
    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_pages(path: str | Path, file_name: str) -> list[dict[str, Any]]:
    """Extract text and page metadata from each page of a PDF using PyMuPDF."""
    file_path = Path(path)
    pages: list[dict[str, Any]] = []
    with pymupdf.open(str(file_path)) as doc:
        for index, page in enumerate(doc):
            text = page.get_text("text")
            pages.append(
                {
                    "file_name": file_name,
                    "page_number": index + 1,
                    "text": text,
                    "char_count": len(text),
                    "needs_ocr": not bool(text.strip()),
                }
            )
    return pages


def chunk_pages(
    pages: list[dict[str, Any]],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[dict[str, Any]]:
    """Split each page's text into overlapping chunks without crossing page boundaries."""
    settings = get_settings()
    resolved_size = settings.chunk_size if chunk_size is None else chunk_size
    resolved_overlap = settings.chunk_overlap if chunk_overlap is None else chunk_overlap

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=resolved_size,
        chunk_overlap=resolved_overlap,
        add_start_index=True,
    )

    chunks: list[dict[str, Any]] = []
    for page in pages:
        if page.get("needs_ocr"):
            continue

        page_text = page.get("text", "")
        if not page_text.strip():
            continue

        file_name = page["file_name"]
        page_number = page["page_number"]
        docs = splitter.create_documents([page_text])
        search_cursor = 0

        for chunk_index, doc in enumerate(docs):
            chunk_text = doc.page_content
            start_index = doc.metadata.get("start_index", -1)
            if isinstance(start_index, int) and start_index >= 0:
                char_start = start_index
            else:
                found = page_text.find(chunk_text, search_cursor)
                char_start = found if found >= 0 else search_cursor

            char_end = char_start + len(chunk_text)
            search_cursor = max(search_cursor, char_start + 1)

            chunks.append(
                {
                    "chunk_id": f"{file_name}_p{page_number}_c{chunk_index}",
                    "file_name": file_name,
                    "page_number": page_number,
                    "chunk_index": chunk_index,
                    "text": chunk_text,
                    "char_start": char_start,
                    "char_end": char_end,
                }
            )

    return chunks
