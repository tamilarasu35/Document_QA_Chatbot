"""PDF extraction, chunking, and ingestion pipeline."""

import hashlib
import json
import logging
import math
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy import delete, func, select

from app import embeddings
from app.config import get_settings
from app.db import (
    Chunk,
    Document,
    IngestionEvent,
    Page,
    delete_documents_by_file_name,
    get_session,
)
from app.keyword_index import rebuild_keyword_index
from app.ocr import OcrUnavailableError, ocr_page, render_page_image
from app.vector_store import add_chunks, delete_by_file_name, get_collection

logger = logging.getLogger(__name__)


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

    file_bytes = file_path.read_bytes()
    if not file_bytes.startswith(b"%PDF"):
        raise NotPdfError("Uploaded file does not start with a valid %PDF header.")

    try:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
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
                    "ocr_used": False,
                    "ocr_confidence": None,
                    "low_confidence": False,
                    "ocr_error": None,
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
        if page.get("needs_ocr") and not page.get("ocr_used"):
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


def _document_to_dict(
    doc: Document,
    chunk_count: int = 0,
    *,
    duplicate: bool = False,
    ocr_pages_count: int = 0,
    low_confidence_pages_count: int = 0,
) -> dict[str, Any]:
    """Serialize a Document ORM instance to a plain dictionary."""
    return {
        "doc_id": doc.doc_id,
        "file_name": doc.file_name,
        "sha256": doc.sha256,
        "file_size_kb": doc.file_size_kb,
        "page_count": doc.page_count,
        "chunk_count": chunk_count,
        "ocr_pages_count": ocr_pages_count,
        "low_confidence_pages_count": low_confidence_pages_count,
        "status": doc.status,
        "error_message": doc.error_message,
        "uploaded_at": doc.uploaded_at.isoformat() if doc.uploaded_at else None,
        "duplicate": duplicate,
    }


def count_chroma_chunks(
    chunk_ids: list[str],
    *,
    persist_dir: str | Path | None = None,
    collection_name: str | None = None,
) -> int:
    """Count how many of the given chunk IDs currently exist in ChromaDB."""
    if not chunk_ids:
        return 0
    collection = get_collection(persist_dir=persist_dir, collection_name=collection_name)
    found = collection.get(ids=chunk_ids, include=[]) or {}
    return len(found.get("ids") or [])


def _make_event_record(
    *,
    doc_id: str,
    user_id: str | None,
    stage: str,
    status: str,
    detail: dict[str, Any],
    started_at: datetime,
    ended_at: datetime,
) -> IngestionEvent:
    """Create an IngestionEvent ORM object with computed duration_ms."""
    duration_ms = max(0, int((ended_at - started_at).total_seconds() * 1000))
    return IngestionEvent(
        doc_id=doc_id,
        user_id=user_id,
        stage=stage,
        status=status,
        detail_json=json.dumps(detail),
        started_at=started_at,
        ended_at=ended_at,
        duration_ms=duration_ms,
    )


def index_document(
    path: str | Path,
    file_name: str,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    *,
    user_id: str | None = None,
    doc_id: str | None = None,
    cleanup_source: bool = False,
    database_url: str | None = None,
    chroma_dir: str | Path | None = None,
    collection_name: str | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    render_page_fn: Callable[[str | Path, int, int | None], Any] | None = None,
    ocr_fn: Callable[[Any, str | None], tuple[str, float]] | None = None,
    page_images_dir: str | Path | None = None,
    upload_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Validate, deduplicate, extract (with OCR when needed), chunk, embed, and store a PDF."""
    file_path = Path(path)
    size_bytes = file_path.stat().st_size
    validate_pdf(file_path, size_bytes)
    sha = file_sha256(file_path)

    with get_session(database_url) as session:
        if doc_id is not None:
            existing = session.get(Document, doc_id)
            if existing is None:
                size_kb = max(1, (size_bytes + 1023) // 1024) if size_bytes > 0 else 0
                doc = Document(
                    doc_id=doc_id,
                    user_id=user_id,
                    file_name=file_name,
                    sha256=sha,
                    file_size_kb=size_kb,
                    page_count=0,
                    status="processing",
                )
                session.add(doc)
                session.flush()
            else:
                session.execute(delete(Chunk).where(Chunk.doc_id == existing.doc_id))
                session.execute(delete(Page).where(Page.doc_id == existing.doc_id))
                existing.file_name = file_name
                if user_id is not None:
                    existing.user_id = user_id
                existing.sha256 = sha
                existing.status = "processing"
                existing.error_message = None
                existing.page_count = 0
                session.flush()
            resolved_doc_id = doc_id
        else:
            dup_stmt = select(Document).where(Document.sha256 == sha)
            if user_id is not None:
                dup_stmt = dup_stmt.where(Document.user_id == user_id)
            else:
                dup_stmt = dup_stmt.where(Document.user_id.is_(None))
            existing = session.scalar(dup_stmt)
            if existing is not None:
                if existing.status != "failed":
                    existing_chunks = (
                        session.scalar(
                            select(func.count(Chunk.chunk_id)).where(
                                Chunk.doc_id == existing.doc_id
                            )
                        )
                        or 0
                    )
                    ocr_cnt = (
                        session.scalar(
                            select(func.count(Page.page_id)).where(
                                Page.doc_id == existing.doc_id,
                                Page.ocr_used.is_(True),
                            )
                        )
                        or 0
                    )
                    low_cnt = (
                        session.scalar(
                            select(func.count(Page.page_id)).where(
                                Page.doc_id == existing.doc_id,
                                Page.low_confidence.is_(True),
                            )
                        )
                        or 0
                    )
                    return _document_to_dict(
                        existing,
                        chunk_count=existing_chunks,
                        duplicate=True,
                        ocr_pages_count=int(ocr_cnt),
                        low_confidence_pages_count=int(low_cnt),
                    )

                session.execute(delete(Chunk).where(Chunk.doc_id == existing.doc_id))
                session.execute(delete(Page).where(Page.doc_id == existing.doc_id))
                existing.file_name = file_name
                existing.status = "processing"
                existing.error_message = None
                existing.page_count = 0
                session.flush()
                resolved_doc_id = existing.doc_id
            else:
                size_kb = max(1, (size_bytes + 1023) // 1024) if size_bytes > 0 else 0
                doc = Document(
                    user_id=user_id,
                    file_name=file_name,
                    sha256=sha,
                    file_size_kb=size_kb,
                    page_count=0,
                    status="processing",
                )
                session.add(doc)
                session.flush()
                resolved_doc_id = doc.doc_id

    doc_id = resolved_doc_id

    try:
        settings = get_settings()
        events_to_save: list[IngestionEvent] = []
        size_kb = max(1, (size_bytes + 1023) // 1024) if size_bytes > 0 else 0

        # Stage 1: upload
        t_upload_start = datetime.now(UTC)
        stored_uploads_dir = Path(
            settings.upload_dir if upload_dir is None else upload_dir
        )
        stored_uploads_dir.mkdir(parents=True, exist_ok=True)
        stored_pdf_path = stored_uploads_dir / f"{doc_id}.pdf"
        if file_path.resolve() != stored_pdf_path.resolve():
            shutil.copy2(file_path, stored_pdf_path)
            if cleanup_source:
                file_path.unlink(missing_ok=True)
            file_path = stored_pdf_path
        t_upload_end = datetime.now(UTC)
        events_to_save.append(
            _make_event_record(
                doc_id=doc_id,
                user_id=user_id,
                stage="upload",
                status="ok",
                detail={"file_name": file_name, "size_kb": size_kb, "sha256": sha[:12]},
                started_at=t_upload_start,
                ended_at=t_upload_end,
            )
        )

        # Stage 2: validate
        t_val_start = datetime.now(UTC)
        with pymupdf.open(str(file_path)) as pdf_check:
            val_page_count = pdf_check.page_count
        t_val_end = datetime.now(UTC)
        events_to_save.append(
            _make_event_record(
                doc_id=doc_id,
                user_id=user_id,
                stage="validate",
                status="ok",
                detail={"is_pdf": True, "encrypted": False, "page_count": val_page_count},
                started_at=t_val_start,
                ended_at=t_val_end,
            )
        )

        renderer = render_page_image if render_page_fn is None else render_page_fn
        recognizer = ocr_page if ocr_fn is None else ocr_fn
        images_root = Path(
            settings.page_images_dir if page_images_dir is None else page_images_dir
        )

        # Stage 3: extract
        t_ext_start = datetime.now(UTC)
        pages = extract_pages(file_path, file_name)
        t_ext_end = datetime.now(UTC)
        pages_with_text = sum(1 for p in pages if not p.get("needs_ocr"))
        pages_empty = sum(1 for p in pages if p.get("needs_ocr"))
        chars_total = sum(int(p.get("char_count", 0)) for p in pages)
        events_to_save.append(
            _make_event_record(
                doc_id=doc_id,
                user_id=user_id,
                stage="extract",
                status="ok",
                detail={
                    "pages_with_text": pages_with_text,
                    "pages_empty": pages_empty,
                    "chars_total": chars_total,
                },
                started_at=t_ext_start,
                ended_at=t_ext_end,
            )
        )

        # Stage 4: ocr
        t_ocr_start = datetime.now(UTC)
        ocr_errors: list[str] = []

        for page_data in pages:
            if not page_data.get("needs_ocr"):
                continue
            if not settings.ocr_enabled:
                page_data["ocr_error"] = "OCR is disabled (OCR_ENABLED=false)."
                continue

            page_num = int(page_data["page_number"])
            try:
                rendered_image = renderer(file_path, page_num, settings.ocr_dpi)
                doc_image_dir = images_root / doc_id
                doc_image_dir.mkdir(parents=True, exist_ok=True)
                rendered_image.save(str(doc_image_dir / f"{page_num}.png"))

                ocr_text, mean_conf = recognizer(rendered_image, settings.ocr_langs)
                page_data["ocr_used"] = True
                page_data["ocr_confidence"] = float(mean_conf)
                page_data["low_confidence"] = bool(mean_conf < settings.ocr_min_confidence)
                page_data["text"] = ocr_text
                page_data["char_count"] = len(ocr_text)
            except (OcrUnavailableError, OSError, RuntimeError, ValueError) as exc:
                reason = str(exc) or exc.__class__.__name__
                logger.warning(
                    "OCR skipped for '%s' page %d: %s",
                    file_name,
                    page_num,
                    reason,
                )
                page_data["ocr_used"] = False
                page_data["ocr_error"] = reason
                ocr_errors.append(f"Page {page_num}: {reason}")
        t_ocr_end = datetime.now(UTC)

        ocr_used_pages = [p for p in pages if p.get("ocr_used")]
        low_conf_pages = [int(p["page_number"]) for p in pages if p.get("low_confidence")]
        mean_ocr_conf = (
            round(
                sum(float(p["ocr_confidence"]) for p in ocr_used_pages) / len(ocr_used_pages),
                2,
            )
            if ocr_used_pages
            else None
        )
        if not settings.ocr_enabled:
            ocr_stage_status = "skipped"
            ocr_detail: dict[str, Any] = {
                "status": "skipped",
                "pages_ocr_used": 0,
                "mean_confidence": None,
                "low_confidence_pages": [],
            }
        else:
            ocr_stage_status = "warning" if (ocr_errors or low_conf_pages) else "ok"
            ocr_detail = {
                "pages_ocr_used": len(ocr_used_pages),
                "mean_confidence": mean_ocr_conf,
                "low_confidence_pages": low_conf_pages,
            }
        events_to_save.append(
            _make_event_record(
                doc_id=doc_id,
                user_id=user_id,
                stage="ocr",
                status=ocr_stage_status,
                detail=ocr_detail,
                started_at=t_ocr_start,
                ended_at=t_ocr_end,
            )
        )

        # Stage 5: chunk
        t_chunk_start = datetime.now(UTC)
        resolved_chunk_size = settings.chunk_size if chunk_size is None else chunk_size
        resolved_chunk_overlap = (
            settings.chunk_overlap if chunk_overlap is None else chunk_overlap
        )
        chunks = chunk_pages(
            pages,
            chunk_size=resolved_chunk_size,
            chunk_overlap=resolved_chunk_overlap,
        )
        if user_id is not None:
            for chunk in chunks:
                chunk["chunk_id"] = (
                    f"{doc_id}_p{chunk['page_number']}_c{chunk['chunk_index']}"
                )
                chunk["user_id"] = str(user_id)
        t_chunk_end = datetime.now(UTC)
        avg_chunk_chars = (
            round(sum(len(c["text"]) for c in chunks) / len(chunks), 1)
            if chunks
            else 0.0
        )
        pages_skipped = sum(
            1 for p in pages if p.get("needs_ocr") and not p.get("ocr_used")
        )
        events_to_save.append(
            _make_event_record(
                doc_id=doc_id,
                user_id=user_id,
                stage="chunk",
                status="ok",
                detail={
                    "chunk_count": len(chunks),
                    "avg_chunk_chars": avg_chunk_chars,
                    "chunk_size": resolved_chunk_size,
                    "chunk_overlap": resolved_chunk_overlap,
                    "pages_skipped": pages_skipped,
                },
                started_at=t_chunk_start,
                ended_at=t_chunk_end,
            )
        )

        # Stage 6: embed
        t_embed_start = datetime.now(UTC)
        embedder = embeddings.embed_texts if embed_fn is None else embed_fn
        vectors = embedder([c["text"] for c in chunks]) if chunks else []
        t_embed_end = datetime.now(UTC)
        embed_duration_ms = max(0, int((t_embed_end - t_embed_start).total_seconds() * 1000))
        batch_count = (
            math.ceil(len(chunks) / max(1, settings.embedding_batch_size))
            if chunks
            else 0
        )
        emb_model_name = (
            settings.gemini_embedding_model
            if settings.embedding_provider.strip().lower() == "gemini"
            else (
                settings.local_embedding_model
                if settings.embedding_provider.strip().lower() == "local"
                else settings.embedding_model
            )
        )
        events_to_save.append(
            _make_event_record(
                doc_id=doc_id,
                user_id=user_id,
                stage="embed",
                status="ok",
                detail={
                    "embedding_model": emb_model_name,
                    "batch_count": batch_count,
                    "embedding_api_calls": batch_count,
                    "duration_ms": embed_duration_ms,
                    "estimated_cost_usd": 0.0,
                },
                started_at=t_embed_start,
                ended_at=t_embed_end,
            )
        )

        # Stage 7: index
        t_idx_start = datetime.now(UTC)
        if chunks:
            add_chunks(
                chunks,
                vectors,
                user_id=user_id,
                persist_dir=chroma_dir,
                collection_name=collection_name,
            )
        chunk_ids_list = [str(c["chunk_id"]) for c in chunks]
        chroma_count = count_chroma_chunks(
            chunk_ids_list,
            persist_dir=chroma_dir,
            collection_name=collection_name,
        )
        sqlite_chunk_count = len(chunks)
        counts_match = chroma_count == sqlite_chunk_count
        t_idx_end = datetime.now(UTC)
        events_to_save.append(
            _make_event_record(
                doc_id=doc_id,
                user_id=user_id,
                stage="index",
                status="ok" if counts_match else "warning",
                detail={
                    "chroma_count": chroma_count,
                    "sqlite_chunk_count": sqlite_chunk_count,
                    "match": counts_match,
                },
                started_at=t_idx_start,
                ended_at=t_idx_end,
            )
        )

        with get_session(database_url) as session:
            db_doc = session.get(Document, doc_id)
            assert db_doc is not None

            session.execute(delete(IngestionEvent).where(IngestionEvent.doc_id == doc_id))

            page_id_by_number: dict[int, int] = {}
            for page_data in pages:
                page_row = Page(
                    doc_id=doc_id,
                    page_number=int(page_data["page_number"]),
                    char_count=int(page_data["char_count"]),
                    needs_ocr=bool(page_data["needs_ocr"]),
                    ocr_used=bool(page_data.get("ocr_used", False)),
                    ocr_confidence=page_data.get("ocr_confidence"),
                    low_confidence=bool(page_data.get("low_confidence", False)),
                    ocr_error=page_data.get("ocr_error"),
                )
                session.add(page_row)
                session.flush()
                page_id_by_number[int(page_data["page_number"])] = page_row.page_id

            for chunk_data in chunks:
                chunk_text = str(chunk_data["text"])
                token_count = max(1, len(chunk_text) // 4) if chunk_text else 0
                chunk_id = str(chunk_data["chunk_id"])
                session.add(
                    Chunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        page_id=page_id_by_number[int(chunk_data["page_number"])],
                        chunk_index=int(chunk_data["chunk_index"]),
                        text=chunk_text,
                        token_count=token_count,
                        char_start=int(chunk_data["char_start"]),
                        char_end=int(chunk_data["char_end"]),
                        vector_id=chunk_id,
                    )
                )

            ocr_pages_count = sum(1 for p in pages if p.get("ocr_used"))
            low_confidence_pages_count = sum(1 for p in pages if p.get("low_confidence"))
            db_doc.page_count = len(pages)
            db_doc.status = "ready"
            db_doc.error_message = "; ".join(ocr_errors) if ocr_errors else None

            # Stage 8: ready
            t_ready = datetime.now(UTC)
            events_to_save.append(
                _make_event_record(
                    doc_id=doc_id,
                    user_id=user_id,
                    stage="ready",
                    status="ok",
                    detail={
                        "status": "ready",
                        "page_count": len(pages),
                        "chunk_count": len(chunks),
                    },
                    started_at=t_ready,
                    ended_at=t_ready,
                )
            )
            for ev in events_to_save:
                session.add(ev)

            session.flush()
            result_dict = _document_to_dict(
                db_doc,
                chunk_count=len(chunks),
                duplicate=False,
                ocr_pages_count=ocr_pages_count,
                low_confidence_pages_count=low_confidence_pages_count,
            )
        if database_url is None or database_url == settings.database_url:
            rebuild_keyword_index(database_url)
        return result_dict
    except Exception as exc:
        logger.exception("Failed to index document '%s' (doc_id=%s)", file_name, doc_id)
        with get_session(database_url) as session:
            db_doc = session.get(Document, doc_id)
            assert db_doc is not None
            db_doc.status = "failed"
            db_doc.error_message = str(exc)
            t_fail = datetime.now(UTC)
            session.add(
                _make_event_record(
                    doc_id=doc_id,
                    user_id=user_id,
                    stage="ready",
                    status="failed",
                    detail={"status": "failed", "error": str(exc)},
                    started_at=t_fail,
                    ended_at=t_fail,
                )
            )
            session.flush()
            return _document_to_dict(db_doc, chunk_count=0, duplicate=False)


def delete_document(
    file_name: str,
    *,
    user_id: str | None = None,
    database_url: str | None = None,
    chroma_dir: str | Path | None = None,
    collection_name: str | None = None,
) -> dict[str, int]:
    """Delete a document's vectors from ChromaDB, its DB rows, and page images."""
    settings = get_settings()
    with get_session(database_url) as session:
        stmt = select(Document.doc_id).where(Document.file_name == file_name)
        if user_id is not None:
            stmt = stmt.where(Document.user_id == user_id)
        doc_ids = list(session.scalars(stmt).all())
    vectors_deleted = delete_by_file_name(
        file_name,
        user_id=user_id,
        persist_dir=chroma_dir,
        collection_name=collection_name,
    )
    documents_deleted = delete_documents_by_file_name(
        file_name,
        user_id=user_id,
        database_url=database_url,
    )
    for did in doc_ids:
        shutil.rmtree(Path(settings.page_images_dir) / did, ignore_errors=True)
        (Path(settings.upload_dir) / f"{did}.pdf").unlink(missing_ok=True)
    if database_url is None or database_url == settings.database_url:
        rebuild_keyword_index(database_url)
    return {
        "vectors_deleted": vectors_deleted,
        "documents_deleted": documents_deleted,
    }
