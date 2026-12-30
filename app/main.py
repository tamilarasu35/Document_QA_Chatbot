"""FastAPI application entry point for DocQA."""

import asyncio
import json
import logging
import shutil
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx
import pandas as pd
from anthropic import APIError as AnthropicAPIError
from fastapi import (
    Body,
    Depends,
    FastAPI,
    File,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from openai import APIError as OpenAIAPIError
from pydantic import BaseModel, Field, field_validator, model_validator
from sqlalchemy import case, delete, func, select
from sqlalchemy.exc import SQLAlchemyError

from app.answer import ask, stream_ask
from app.auth import get_current_user, validate_jwt_secret
from app.auth import router as auth_router
from app.config import get_settings
from app.db import (
    ChatSession,
    Chunk,
    Document,
    GeneratedQuestion,
    IngestionEvent,
    Message,
    Page,
    QueryLog,
    QueryTrace,
    Retrieval,
    User,
    get_session,
    init_db,
)
from app.highlight import render_highlight_with_status
from app.ingest import (
    CorruptPdfError,
    PdfValidationError,
    count_chroma_chunks,
    file_sha256,
    index_document,
    validate_pdf,
)
from app.keyword_index import rebuild_keyword_index
from app.questions import QuestionGenerationError, generate_questions
from app.vector_store import delete_by_file_name, get_collection
from app.worker import enqueue_ingest_job, get_job_status
from eval.run_eval import run_evaluation

logger = logging.getLogger(__name__)

_runtime_overrides: dict[str, Any] = {}

_AVAILABLE_MODELS: list[dict[str, str]] = [
    {"id": "gemini-3.5-flash-lite", "label": "Gemini 3.5 Flash Lite"},
    {"id": "gemini-3-flash-preview", "label": "Gemini 3 Flash Preview"},
    {"id": "claude-sonnet-4-20250514", "label": "Claude Sonnet 4"},
    {"id": "claude-3-7-sonnet-latest", "label": "Claude 3.7 Sonnet"},
    {"id": "claude-3-5-sonnet-latest", "label": "Claude 3.5 Sonnet"},
    {"id": "claude-3-5-haiku-latest", "label": "Claude 3.5 Haiku"},
]


def _safe_unlink(path: Path) -> None:
    """Remove a temporary file without failing on transient Windows file locks."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.debug("Could not immediately remove temporary file %s", path)


def _find_uploaded_file(upload_dir: Path, file_name: str) -> Path | None:
    """Find the most recent uploaded PDF matching file_name in upload_dir."""
    if not upload_dir.exists():
        return None
    suffix = f"_{file_name}"
    matches = [
        p for p in upload_dir.iterdir() if p.is_file() and p.name.endswith(suffix)
    ]
    if not matches:
        return None
    matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0]


def _current_settings_payload() -> dict[str, Any]:
    """Build current effective settings dictionary combining config defaults and runtime overrides."""
    settings = get_settings()
    default_chunk_tokens = max(1, settings.chunk_size // max(1, settings.chars_per_token))
    model_name = str(_runtime_overrides.get("model_name", settings.model_name))
    model_ids = {m["id"] for m in _AVAILABLE_MODELS}
    models = list(_AVAILABLE_MODELS)
    if model_name not in model_ids:
        models.insert(0, {"id": model_name, "label": model_name})

    return {
        "top_k": int(_runtime_overrides.get("top_k", settings.top_k)),
        "score_threshold": float(
            _runtime_overrides.get("score_threshold", settings.score_threshold)
        ),
        "chunk_size_tokens": int(
            _runtime_overrides.get("chunk_size_tokens", default_chunk_tokens)
        ),
        "model_name": model_name,
        "show_metadata": bool(_runtime_overrides.get("show_metadata", True)),
        "available_models": models,
    }


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Validate JWT_SECRET, initialize SQLite tables, and build keyword index on startup."""
    validate_jwt_secret()
    settings = get_settings()
    Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
    (Path(settings.upload_dir) / "tmp").mkdir(parents=True, exist_ok=True)
    init_db()
    rebuild_keyword_index()
    yield


app = FastAPI(title="DocQA API", version="0.1.0", lifespan=lifespan)
app.include_router(auth_router)

_cors_origins = [
    origin.strip()
    for origin in get_settings().cors_origins.split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SessionCreateRequest(BaseModel):
    """Optional payload for creating a chat session."""

    title: str = "New chat"


class SessionUpdateRequest(BaseModel):
    """Payload for renaming a chat session."""

    title: str = Field(..., min_length=1, max_length=200)


class AskRequest(BaseModel):
    """Request body for asking a question against indexed documents."""

    session_id: str
    question: str
    file_name: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=10)
    score_threshold: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        """Reject empty or overly long questions with clear 422 validation messages."""
        settings = get_settings()
        if not value or not value.strip():
            raise ValueError("Question must not be empty or whitespace-only.")
        if len(value) > settings.max_question_chars:
            raise ValueError(
                f"Question length must not exceed {settings.max_question_chars} characters."
            )
        return value.strip()


class FeedbackRequest(BaseModel):
    """Request body for setting message feedback."""

    feedback: Literal["up", "down", "none"]


class SettingsUpdateRequest(BaseModel):
    """Request body for updating runtime RAG settings."""

    top_k: int | None = Field(default=None, ge=1, le=10)
    score_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    chunk_size_tokens: Literal[300, 500, 800] | None = None
    model_name: str | None = None
    show_metadata: bool | None = None


class EvalRunRequest(BaseModel):
    """Optional request body for triggering evaluation."""

    use_judge: bool = False


class GenerateQuestionsRequest(BaseModel):
    """Request body for generating study questions from a document or page range."""

    count: int = Field(default=10, ge=1, le=30)
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    language: Literal["en", "ta"] = "en"
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def check_page_range(self) -> "GenerateQuestionsRequest":
        """Reject inverted page ranges with a clear 422 validation error."""
        if (
            self.page_start is not None
            and self.page_end is not None
            and self.page_start > self.page_end
        ):
            raise ValueError("page_start must not be greater than page_end.")
        return self


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Log unexpected server errors and return a safe 500 error without stack traces."""
    logger.exception("Unhandled exception during API request: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected internal server error occurred."},
    )


@app.get("/health")
def health() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}


@app.post("/documents", status_code=status.HTTP_202_ACCEPTED)
def upload_document(
    file: Annotated[UploadFile, File()],
    current_user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    """Validate PDF, save to data/uploads/tmp, and enqueue background indexing on RQ."""
    settings = get_settings()
    tmp_dir = Path(settings.upload_dir) / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    original_name = Path(file.filename or "upload.pdf").name
    temp_path = tmp_dir / f"{uuid.uuid4()}_{original_name}"

    chunk_size_chars: int | None = None
    chunk_overlap_chars: int | None = None
    if "chunk_size_tokens" in _runtime_overrides:
        chunk_size_chars = (
            int(_runtime_overrides["chunk_size_tokens"]) * settings.chars_per_token
        )
        chunk_overlap_chars = round(chunk_size_chars * settings.chunk_overlap_ratio)

    try:
        content = file.file.read()
        temp_path.write_bytes(content)
        validate_pdf(temp_path, len(content))
        sha = file_sha256(temp_path)
    except CorruptPdfError as exc:
        try:
            sha = file_sha256(temp_path)
            size_kb = max(1, (len(content) + 1023) // 1024) if content else 0
            with get_session() as session:
                existing = session.scalar(
                    select(Document).where(
                        Document.user_id == current_user.user_id,
                        Document.sha256 == sha,
                    )
                )
                if existing is None:
                    session.add(
                        Document(
                            user_id=current_user.user_id,
                            file_name=original_name,
                            sha256=sha,
                            file_size_kb=size_kb,
                            page_count=0,
                            status="failed",
                            error_message=str(exc),
                        )
                    )
        except (OSError, SQLAlchemyError):
            logger.debug("Could not persist failed corrupt PDF metadata for %s", original_name)
        _safe_unlink(temp_path)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PdfValidationError as exc:
        _safe_unlink(temp_path)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        file.file.close()

    size_kb = max(1, (len(content) + 1023) // 1024) if content else 0
    with get_session() as session:
        existing = session.scalar(
            select(Document).where(
                Document.user_id == current_user.user_id,
                Document.sha256 == sha,
            )
        )
        if existing is not None and existing.status != "failed":
            _safe_unlink(temp_path)
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content={
                    "doc_id": existing.doc_id,
                    "file_name": existing.file_name,
                    "page_count": existing.page_count,
                    "status": existing.status,
                    "duplicate": True,
                },
            )

        if existing is not None:
            session.execute(delete(Chunk).where(Chunk.doc_id == existing.doc_id))
            session.execute(delete(Page).where(Page.doc_id == existing.doc_id))
            existing.file_name = original_name
            existing.status = "processing"
            existing.error_message = None
            existing.page_count = 0
            session.flush()
            doc_id = existing.doc_id
        else:
            doc = Document(
                user_id=current_user.user_id,
                file_name=original_name,
                sha256=sha,
                file_size_kb=size_kb,
                page_count=0,
                status="processing",
            )
            session.add(doc)
            session.flush()
            doc_id = doc.doc_id

    try:
        job = enqueue_ingest_job(
            str(temp_path),
            original_name,
            doc_id=doc_id,
            user_id=current_user.user_id,
            chunk_size=chunk_size_chars,
            chunk_overlap=chunk_overlap_chars,
        )
    except Exception as exc:
        logger.exception("Failed to enqueue ingestion job for doc_id=%s", doc_id)
        _safe_unlink(temp_path)
        with get_session() as session:
            db_doc = session.get(Document, doc_id)
            if db_doc is not None:
                db_doc.status = "failed"
                db_doc.error_message = "Background queue unavailable."
        raise HTTPException(
            status_code=503,
            detail="Background indexing queue is temporarily unavailable.",
        ) from exc

    return {
        "doc_id": doc_id,
        "job_id": job.id,
        "status": "processing",
    }


@app.get("/jobs/{job_id}")
def get_ingest_job_status(
    job_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    """Return status ('queued'|'started'|'finished'|'failed') for the current user's job."""
    job_info = get_job_status(job_id)
    if job_info is None or job_info.get("user_id") != current_user.user_id:
        raise HTTPException(status_code=404, detail="Job not found.")
    return {
        "job_id": job_info["job_id"],
        "status": job_info["status"],
        "error": job_info["error"],
        "doc_id": job_info["doc_id"],
    }


@app.get("/documents")
def list_documents(
    current_user: Annotated[User, Depends(get_current_user)],
) -> list[dict[str, Any]]:
    """List the authenticated user's indexed documents with status, page, chunk, and OCR counts."""
    with get_session() as session:
        docs = session.scalars(
            select(Document)
            .where(Document.user_id == current_user.user_id)
            .order_by(Document.uploaded_at.desc())
        ).all()
        doc_ids = [d.doc_id for d in docs]
        if not doc_ids:
            return []
        chunk_counts = dict(
            session.execute(
                select(Chunk.doc_id, func.count(Chunk.chunk_id))
                .where(Chunk.doc_id.in_(doc_ids))
                .group_by(Chunk.doc_id)
            ).all()
        )
        ocr_rows = session.execute(
            select(
                Page.doc_id,
                func.sum(case((Page.ocr_used.is_(True), 1), else_=0)),
                func.sum(case((Page.low_confidence.is_(True), 1), else_=0)),
            )
            .where(Page.doc_id.in_(doc_ids))
            .group_by(Page.doc_id)
        ).all()
        ocr_stats = {
            doc_id: (int(ocr_cnt or 0), int(low_cnt or 0))
            for doc_id, ocr_cnt, low_cnt in ocr_rows
        }

        return [
            {
                "doc_id": doc.doc_id,
                "file_name": doc.file_name,
                "status": doc.status,
                "page_count": doc.page_count,
                "chunk_count": int(chunk_counts.get(doc.doc_id, 0) or 0),
                "ocr_pages_count": ocr_stats.get(doc.doc_id, (0, 0))[0],
                "low_confidence_pages_count": ocr_stats.get(doc.doc_id, (0, 0))[1],
                "error_message": doc.error_message,
                "uploaded_at": doc.uploaded_at.isoformat() if doc.uploaded_at else None,
            }
            for doc in docs
        ]


@app.get("/documents/{doc_id}/file")
def download_document_file(
    doc_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
) -> FileResponse:
    """Serve the authenticated user's stored PDF file inline for page-level viewing."""
    settings = get_settings()
    with get_session() as session:
        doc = session.scalar(
            select(Document).where(
                Document.doc_id == doc_id,
                Document.user_id == current_user.user_id,
            )
        )
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        file_name = doc.file_name

    upload_dir = Path(settings.upload_dir)
    doc_pdf = upload_dir / f"{doc_id}.pdf"
    pdf_path = doc_pdf if doc_pdf.is_file() else _find_uploaded_file(upload_dir, file_name)
    if pdf_path is None:
        raise HTTPException(status_code=404, detail="PDF file not found on disk.")

    return FileResponse(
        path=pdf_path,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{file_name}"'},
    )


@app.get("/citations/{chunk_id}/image")
def get_citation_image(
    chunk_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
) -> Response:
    """Return a 150 DPI PNG of the citation page with the chunk snippet highlighted."""
    with get_session() as session:
        row = session.execute(
            select(Chunk, Document, Page)
            .join(Document, Document.doc_id == Chunk.doc_id)
            .join(Page, Page.page_id == Chunk.page_id)
            .where(
                Chunk.chunk_id == chunk_id,
                Document.user_id == current_user.user_id,
            )
        ).first()
        if row is None:
            raise HTTPException(status_code=404, detail="Citation chunk not found.")
        chunk, doc, page = row
        doc_id = doc.doc_id
        file_name = doc.file_name
        page_number = int(page.page_number)
        snippet = chunk.text

    try:
        png_bytes, highlight_status = render_highlight_with_status(
            doc_id,
            page_number,
            snippet,
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="Source PDF file is not available for citation rendering.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    headers = {
        "file_name": file_name,
        "page_number": str(page_number),
    }
    if highlight_status == "approximate":
        headers["X-Highlight"] = "approximate"
    elif highlight_status == "ocr":
        headers["X-Highlight"] = "ocr"

    return Response(content=png_bytes, media_type="image/png", headers=headers)


@app.post("/documents/{doc_id}/reindex")
def reindex_document(
    doc_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    """Re-index an existing stored PDF owned by the current user."""
    settings = get_settings()
    with get_session() as session:
        doc = session.scalar(
            select(Document).where(
                Document.doc_id == doc_id,
                Document.user_id == current_user.user_id,
            )
        )
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        file_name = doc.file_name

    upload_dir = Path(settings.upload_dir)
    doc_pdf = upload_dir / f"{doc_id}.pdf"
    pdf_path = doc_pdf if doc_pdf.is_file() else _find_uploaded_file(upload_dir, file_name)
    if pdf_path is None:
        raise HTTPException(
            status_code=404,
            detail="Stored PDF file is not available for re-indexing.",
        )

    with get_session() as session:
        existing_doc = session.scalar(
            select(Document).where(
                Document.doc_id == doc_id,
                Document.user_id == current_user.user_id,
            )
        )
        if existing_doc is not None:
            other_with_same_name = session.scalar(
                select(func.count(Document.doc_id)).where(
                    Document.user_id == current_user.user_id,
                    Document.file_name == file_name,
                    Document.doc_id != doc_id,
                )
            )
            if not other_with_same_name:
                delete_by_file_name(file_name, user_id=current_user.user_id)
            session.delete(existing_doc)

    chunk_size_chars: int | None = None
    chunk_overlap_chars: int | None = None
    if "chunk_size_tokens" in _runtime_overrides:
        chunk_size_chars = (
            int(_runtime_overrides["chunk_size_tokens"]) * settings.chars_per_token
        )
        chunk_overlap_chars = round(chunk_size_chars * settings.chunk_overlap_ratio)

    result = index_document(
        pdf_path,
        file_name,
        user_id=current_user.user_id,
        chunk_size=chunk_size_chars,
        chunk_overlap=chunk_overlap_chars,
    )
    if result.get("status") == "failed":
        raise HTTPException(
            status_code=503,
            detail="Re-indexing failed due to an upstream embedding or configuration error.",
        )

    return {
        "doc_id": result["doc_id"],
        "file_name": result["file_name"],
        "page_count": result["page_count"],
        "chunk_count": result["chunk_count"],
        "status": result["status"],
    }


@app.delete("/documents/{doc_id}")
def remove_document(
    doc_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    """Delete a document owned by the current user along with its vectors and files."""
    settings = get_settings()
    with get_session() as session:
        doc = session.scalar(
            select(Document).where(
                Document.doc_id == doc_id,
                Document.user_id == current_user.user_id,
            )
        )
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")

        file_name = doc.file_name
        other_with_same_name = session.scalar(
            select(func.count(Document.doc_id)).where(
                Document.user_id == current_user.user_id,
                Document.file_name == file_name,
                Document.doc_id != doc_id,
            )
        )
        if not other_with_same_name:
            delete_by_file_name(file_name, user_id=current_user.user_id)

        session.delete(doc)

    shutil.rmtree(Path(settings.page_images_dir) / doc_id, ignore_errors=True)
    rebuild_keyword_index()
    upload_dir = Path(settings.upload_dir)
    _safe_unlink(upload_dir / f"{doc_id}.pdf")

    return {"deleted": True, "doc_id": doc_id}


@app.post("/sessions")
def create_session(
    current_user: Annotated[User, Depends(get_current_user)],
    body: Annotated[SessionCreateRequest | None, Body()] = None,
) -> dict[str, Any]:
    """Create a new chat session owned by the authenticated user."""
    title = body.title.strip() if body and body.title.strip() else "New chat"
    with get_session() as session:
        chat_session = ChatSession(user_id=current_user.user_id, title=title)
        session.add(chat_session)
        session.flush()
        return {
            "session_id": chat_session.session_id,
            "title": chat_session.title,
            "created_at": chat_session.created_at.isoformat(),
        }


@app.get("/sessions/{session_id}")
def get_session_details(
    session_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    """Return metadata for a chat session owned by the current user."""
    with get_session() as session:
        chat_session = session.scalar(
            select(ChatSession).where(
                ChatSession.session_id == session_id,
                ChatSession.user_id == current_user.user_id,
            )
        )
        if chat_session is None:
            raise HTTPException(status_code=404, detail="Chat session not found.")
        return {
            "session_id": chat_session.session_id,
            "title": chat_session.title,
            "created_at": chat_session.created_at.isoformat(),
        }


@app.patch("/sessions/{session_id}")
def rename_session(
    session_id: str,
    body: SessionUpdateRequest,
    current_user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    """Rename a chat session title owned by the current user."""
    title = body.title.strip()
    if not title:
        raise HTTPException(status_code=422, detail="Session title must not be empty.")
    with get_session() as session:
        chat_session = session.scalar(
            select(ChatSession).where(
                ChatSession.session_id == session_id,
                ChatSession.user_id == current_user.user_id,
            )
        )
        if chat_session is None:
            raise HTTPException(status_code=404, detail="Chat session not found.")
        chat_session.title = title
        session.flush()
        return {
            "session_id": chat_session.session_id,
            "title": chat_session.title,
            "created_at": chat_session.created_at.isoformat(),
        }


@app.post("/ask")
def ask_question(
    body: AskRequest,
    current_user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    """Persist a user question, run user-isolated RAG with refusal/citations, and log the result."""
    settings = get_settings()
    effective = _current_settings_payload()
    resolved_top_k = body.top_k if body.top_k is not None else effective["top_k"]
    resolved_threshold = (
        body.score_threshold
        if body.score_threshold is not None
        else (None if settings.rerank_enabled else effective["score_threshold"])
    )
    resolved_model = effective["model_name"]

    with get_session() as session:
        chat_session = session.scalar(
            select(ChatSession).where(
                ChatSession.session_id == body.session_id,
                ChatSession.user_id == current_user.user_id,
            )
        )
        if chat_session is None:
            raise HTTPException(status_code=404, detail="Chat session not found.")

    try:
        result = ask(
            body.question,
            file_name=body.file_name,
            k=resolved_top_k,
            score_threshold=resolved_threshold,
            user_id=current_user.user_id,
            model_name=resolved_model,
        )
    except (ValueError, AnthropicAPIError, OpenAIAPIError, httpx.HTTPError) as exc:
        logger.warning("Upstream LLM/embedding configuration or API failure: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Question answering service is temporarily unavailable due to an upstream API or configuration error.",
        ) from exc

    with get_session() as session:
        user_message = Message(
            session_id=body.session_id,
            role="user",
            content=body.question,
            feedback="none",
        )
        assistant_message = Message(
            session_id=body.session_id,
            role="assistant",
            content=result["answer"],
            feedback="none",
        )
        session.add(user_message)
        session.add(assistant_message)
        session.flush()

        query_log = QueryLog(
            message_id=assistant_message.message_id,
            question=body.question,
            top_k=resolved_top_k,
            best_score=result.get("best_score"),
            refused=result["refused"],
            route_used=str(result.get("route_used", "qa")),
            batches_used=int(result.get("batches_used", 0)),
            latency_ms=result["latency_ms"],
            input_tokens=result["input_tokens"],
            output_tokens=result["output_tokens"],
            cost_usd=result["cost_usd"],
        )
        session.add(query_log)
        session.flush()

        sources = result.get("sources") or []
        candidate_ids = [str(s["chunk_id"]) for s in sources if s.get("chunk_id")]
        existing_chunk_ids = (
            set(
                session.scalars(
                    select(Chunk.chunk_id).where(Chunk.chunk_id.in_(candidate_ids))
                ).all()
            )
            if candidate_ids
            else set()
        )

        for rank, source in enumerate(sources, start=1):
            chunk_id = source.get("chunk_id")
            if chunk_id and chunk_id in existing_chunk_ids:
                session.add(
                    Retrieval(
                        query_id=query_log.query_id,
                        chunk_id=str(chunk_id),
                        rank=rank,
                        score=float(source["score"]),
                    )
                )

        _add_query_trace_in_session(
            session,
            user_id=current_user.user_id,
            question=body.question,
            file_name_filter=body.file_name,
            result=result,
        )
        message_id = assistant_message.message_id

    excerpt_limit = settings.source_excerpt_chars
    input_tokens = int(result.get("input_tokens", 0))
    output_tokens = int(result.get("output_tokens", 0))
    route_used = str(result.get("route_used", "qa"))
    formatted_citations = [
        (
            {
                "file_name": c["file_name"],
                "page_start": c.get("page_start", c.get("page_number")),
                "page_end": c.get("page_end", c.get("page_number")),
                "page_number": c.get("page_number", c.get("page_start")),
            }
            if route_used == "summarize"
            else {
                "file_name": c["file_name"],
                "page_number": c["page_number"],
            }
        )
        for c in result["citations"]
    ]
    return {
        "message_id": message_id,
        "answer": result["answer"],
        "refused": result["refused"],
        "route_used": route_used,
        "cached": bool(result.get("cached", False)),
        "citations": formatted_citations,
        "sources": [
            {
                "rank": idx,
                "file_name": s["file_name"],
                "page_number": s["page_number"],
                "score": s["score"],
                "text": str(s["text"])[:excerpt_limit],
            }
            for idx, s in enumerate(result["sources"], start=1)
        ],
        "best_score": result.get("best_score"),
        "latency_ms": result["latency_ms"],
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "cost_usd": result["cost_usd"],
    }


def _sse_event(event_name: str, payload: dict[str, Any]) -> str:
    """Format a Server-Sent Event frame with JSON payload."""
    return f"event: {event_name}\ndata: {json.dumps(payload)}\n\n"


def _add_query_trace_in_session(
    session: Any,
    *,
    user_id: str,
    question: str,
    file_name_filter: str | None,
    result: dict[str, Any],
) -> QueryTrace:
    """Persist a QueryTrace row inside an open SQLAlchemy session."""
    sources = result.get("sources") or []
    citations = result.get("citations") or []

    # Determine which document IDs were involved in this query
    if file_name_filter:
        doc_ids = list(
            session.scalars(
                select(Document.doc_id).where(
                    Document.user_id == user_id,
                    Document.file_name == file_name_filter,
                )
            ).all()
        )
    else:
        referenced_names = {
            str(item["file_name"])
            for item in (*sources, *citations)
            if item.get("file_name")
        }
        if referenced_names:
            doc_ids = list(
                session.scalars(
                    select(Document.doc_id).where(
                        Document.user_id == user_id,
                        Document.file_name.in_(referenced_names),
                    )
                ).all()
            )
        else:
            doc_ids = list(
                session.scalars(
                    select(Document.doc_id).where(
                        Document.user_id == user_id,
                        Document.status != "failed",
                    )
                ).all()
            )

    retrieval_payload = [
        {
            "chunk_id": s.get("chunk_id"),
            "file_name": s.get("file_name"),
            "page_number": s.get("page_number"),
            "vector_score": s.get("vector_score"),
            "bm25_score": s.get("bm25_score"),
            "rerank_score": s.get("rerank_score"),
            "score": float(s.get("score", 0.0)),
            "text": str(s.get("text", ""))[:120],
        }
        for s in sources
    ]

    route_used = str(result.get("route_used", "qa"))
    intent = str(result.get("intent", route_used))
    trace = QueryTrace(
        user_id=user_id,
        doc_ids_json=json.dumps(doc_ids),
        question=question,
        route_used=route_used,
        intent=intent,
        retrieval_json=json.dumps(retrieval_payload),
        refused=bool(result.get("refused", False)),
        refusal_reason=result.get("refusal_reason"),
        answer_chars=len(str(result.get("answer", ""))),
        latency_ms=int(result.get("latency_ms", 0)),
        input_tokens=int(result.get("input_tokens", 0)),
        output_tokens=int(result.get("output_tokens", 0)),
        cost_usd=float(result.get("cost_usd", 0.0)),
    )
    session.add(trace)
    return trace


def _serialize_query_trace(trace: QueryTrace, *, include_retrieval: bool = True) -> dict[str, Any]:
    """Convert a QueryTrace ORM row into an API dictionary."""
    retrieval = json.loads(trace.retrieval_json or "[]")
    top_score = max((float(h.get("score", 0.0)) for h in retrieval), default=None) if retrieval else None
    payload: dict[str, Any] = {
        "trace_id": trace.trace_id,
        "doc_ids": json.loads(trace.doc_ids_json or "[]"),
        "question": trace.question,
        "route_used": trace.route_used,
        "intent": trace.intent,
        "refused": bool(trace.refused),
        "refusal_reason": trace.refusal_reason,
        "top_score": top_score,
        "answer_chars": int(trace.answer_chars),
        "latency_ms": int(trace.latency_ms),
        "input_tokens": int(trace.input_tokens),
        "output_tokens": int(trace.output_tokens),
        "cost_usd": float(trace.cost_usd),
        "created_at": trace.created_at.isoformat() if trace.created_at else None,
    }
    if include_retrieval:
        payload["retrieval"] = retrieval
    return payload


def _compute_trace_totals(traces: list[QueryTrace]) -> dict[str, Any]:
    """Compute total_queries, total_cost_usd, and avg_latency_ms for a list of traces."""
    total_queries = len(traces)
    total_cost = round(sum(float(t.cost_usd) for t in traces), 8)
    avg_latency = (
        round(sum(int(t.latency_ms) for t in traces) / total_queries, 2)
        if total_queries
        else 0.0
    )
    return {
        "total_queries": total_queries,
        "total_cost_usd": total_cost,
        "avg_latency_ms": avg_latency,
    }


def _persist_ask_result(
    session_id: str,
    question: str,
    top_k: int,
    result: dict[str, Any],
    *,
    user_id: str | None = None,
    file_name_filter: str | None = None,
) -> str:
    """Persist user message, assistant message, query log, and retrievals after completion."""
    with get_session() as session:
        user_message = Message(
            session_id=session_id,
            role="user",
            content=question,
            feedback="none",
        )
        assistant_message = Message(
            session_id=session_id,
            role="assistant",
            content=result["answer"],
            feedback="none",
        )
        session.add(user_message)
        session.add(assistant_message)
        session.flush()

        query_log = QueryLog(
            message_id=assistant_message.message_id,
            question=question,
            top_k=top_k,
            best_score=result.get("best_score"),
            refused=result["refused"],
            route_used=str(result.get("route_used", "qa")),
            batches_used=int(result.get("batches_used", 0)),
            latency_ms=result["latency_ms"],
            input_tokens=result["input_tokens"],
            output_tokens=result["output_tokens"],
            cost_usd=result["cost_usd"],
        )
        session.add(query_log)
        session.flush()

        sources = result.get("sources") or []
        candidate_ids = [str(s["chunk_id"]) for s in sources if s.get("chunk_id")]
        existing_chunk_ids = (
            set(
                session.scalars(
                    select(Chunk.chunk_id).where(Chunk.chunk_id.in_(candidate_ids))
                ).all()
            )
            if candidate_ids
            else set()
        )

        for rank, source in enumerate(sources, start=1):
            chunk_id = source.get("chunk_id")
            if chunk_id and chunk_id in existing_chunk_ids:
                session.add(
                    Retrieval(
                        query_id=query_log.query_id,
                        chunk_id=str(chunk_id),
                        rank=rank,
                        score=float(source["score"]),
                    )
                )

        if user_id is not None:
            _add_query_trace_in_session(
                session,
                user_id=user_id,
                question=question,
                file_name_filter=file_name_filter,
                result=result,
            )

        return assistant_message.message_id


@app.post("/ask/stream")
async def ask_question_stream(
    body: AskRequest,
    request: Request,
    current_user: Annotated[User, Depends(get_current_user)],
) -> StreamingResponse:
    """Stream RAG sources, token deltas, and final metadata as Server-Sent Events."""
    settings = get_settings()
    effective = _current_settings_payload()
    resolved_top_k = body.top_k if body.top_k is not None else effective["top_k"]
    resolved_threshold = (
        body.score_threshold
        if body.score_threshold is not None
        else (None if settings.rerank_enabled else effective["score_threshold"])
    )
    resolved_model = effective["model_name"]
    excerpt_limit = settings.source_excerpt_chars

    with get_session() as session:
        chat_session = session.scalar(
            select(ChatSession).where(
                ChatSession.session_id == body.session_id,
                ChatSession.user_id == current_user.user_id,
            )
        )
        if chat_session is None:
            raise HTTPException(status_code=404, detail="Chat session not found.")

    async def _event_stream() -> AsyncIterator[str]:
        stream_gen = stream_ask(
            body.question,
            file_name=body.file_name,
            k=resolved_top_k,
            score_threshold=resolved_threshold,
            user_id=current_user.user_id,
            model_name=resolved_model,
        )
        try:
            for event_name, payload in stream_gen:
                if await request.is_disconnected():
                    logger.info(
                        "Client disconnected during /ask/stream (session_id=%s); aborting without saving partial answer.",
                        body.session_id,
                    )
                    stream_gen.close()
                    return

                if event_name == "sources":
                    formatted_sources = [
                        {
                            "rank": idx,
                            "file_name": s["file_name"],
                            "page_number": s["page_number"],
                            "chunk_id": s.get("chunk_id"),
                            "score": s["score"],
                            "text": str(s["text"])[:excerpt_limit],
                        }
                        for idx, s in enumerate(payload, start=1)
                    ]
                    yield _sse_event("sources", {"sources": formatted_sources})
                elif event_name == "token":
                    yield _sse_event("token", {"text": payload})
                elif event_name == "done":
                    message_id = _persist_ask_result(
                        body.session_id,
                        body.question,
                        resolved_top_k,
                        payload,
                        user_id=current_user.user_id,
                        file_name_filter=body.file_name,
                    )
                    citations = [
                        (
                            {
                                "chunk_id": c.get("chunk_id"),
                                "file_name": c["file_name"],
                                "page_start": c.get("page_start", c.get("page_number")),
                                "page_end": c.get("page_end", c.get("page_number")),
                                "page_number": c.get("page_number", c.get("page_start")),
                            }
                            if payload.get("route_used") == "summarize"
                            else {
                                "chunk_id": c.get("chunk_id"),
                                "file_name": c["file_name"],
                                "page_number": c["page_number"],
                            }
                        )
                        for c in payload.get("citations", [])
                    ]
                    yield _sse_event(
                        "done",
                        {
                            "message_id": message_id,
                            "refused": bool(payload["refused"]),
                            "route_used": str(payload.get("route_used", "qa")),
                            "cached": bool(payload.get("cached", False)),
                            "citations": citations,
                            "latency_ms": int(payload["latency_ms"]),
                            "cost_usd": float(payload["cost_usd"]),
                        },
                    )
        except (asyncio.CancelledError, GeneratorExit):
            logger.info(
                "Stream cancelled/closed during /ask/stream (session_id=%s); partial answer not saved.",
                body.session_id,
            )
            stream_gen.close()
            raise
        except (ValueError, AnthropicAPIError, OpenAIAPIError, httpx.HTTPError) as exc:
            logger.warning("Upstream error during /ask/stream: %s", exc)
            stream_gen.close()
            yield _sse_event(
                "error",
                {
                    "detail": "Question answering stream is temporarily unavailable due to an upstream API or configuration error."
                },
            )
        except Exception:
            logger.exception("Unexpected error during /ask/stream")
            stream_gen.close()
            yield _sse_event(
                "error",
                {"detail": "An unexpected error occurred while streaming the answer."},
            )
        finally:
            stream_gen.close()

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/messages/{message_id}/feedback")
def update_feedback(
    message_id: str,
    body: FeedbackRequest,
    current_user: Annotated[User, Depends(get_current_user)],
) -> dict[str, str]:
    """Update thumbs up/down/none feedback for a message owned by the current user."""
    with get_session() as session:
        message = session.scalar(
            select(Message)
            .join(ChatSession, ChatSession.session_id == Message.session_id)
            .where(
                Message.message_id == message_id,
                ChatSession.user_id == current_user.user_id,
            )
        )
        if message is None:
            raise HTTPException(status_code=404, detail="Message not found.")
        message.feedback = body.feedback
        session.flush()
        return {"message_id": message.message_id, "feedback": message.feedback}


@app.get("/sessions/{session_id}/messages")
def get_session_messages(
    session_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
) -> list[dict[str, Any]]:
    """Return ordered message history for a chat session owned by the current user."""
    with get_session() as session:
        chat_session = session.scalar(
            select(ChatSession).where(
                ChatSession.session_id == session_id,
                ChatSession.user_id == current_user.user_id,
            )
        )
        if chat_session is None:
            raise HTTPException(status_code=404, detail="Chat session not found.")

        messages = session.scalars(
            select(Message)
            .where(Message.session_id == session_id)
            .order_by(Message.created_at.asc(), Message.role.desc())
        ).all()

        return [
            {
                "message_id": msg.message_id,
                "session_id": msg.session_id,
                "role": msg.role,
                "content": msg.content,
                "feedback": msg.feedback,
                "created_at": msg.created_at.isoformat() if msg.created_at else None,
            }
            for msg in messages
        ]


@app.get("/settings")
def get_runtime_settings(
    _current_user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    """Return effective RAG and UI display settings."""
    return _current_settings_payload()


@app.put("/settings")
def update_runtime_settings(
    body: SettingsUpdateRequest,
    _current_user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    """Update runtime RAG and UI display settings."""
    updates = body.model_dump(exclude_none=True)
    _runtime_overrides.update(updates)
    return _current_settings_payload()


@app.post("/data/clear")
def clear_all_data(
    current_user: Annotated[User, Depends(get_current_user)],
) -> dict[str, bool]:
    """Delete all documents, vectors, sessions, messages, logs, and files for the current user."""
    settings = get_settings()
    collection = get_collection()
    user_vectors = collection.get(where={"user_id": current_user.user_id}, include=[]) or {}
    existing_ids = user_vectors.get("ids") or []
    if existing_ids:
        collection.delete(ids=existing_ids)

    with get_session() as session:
        user_doc_ids = list(
            session.scalars(
                select(Document.doc_id).where(Document.user_id == current_user.user_id)
            ).all()
        )
        user_session_ids = list(
            session.scalars(
                select(ChatSession.session_id).where(
                    ChatSession.user_id == current_user.user_id
                )
            ).all()
        )
        if user_session_ids:
            msg_ids = list(
                session.scalars(
                    select(Message.message_id).where(Message.session_id.in_(user_session_ids))
                ).all()
            )
            if msg_ids:
                query_ids = list(
                    session.scalars(
                        select(QueryLog.query_id).where(QueryLog.message_id.in_(msg_ids))
                    ).all()
                )
                if query_ids:
                    session.execute(delete(Retrieval).where(Retrieval.query_id.in_(query_ids)))
                    session.execute(delete(QueryLog).where(QueryLog.query_id.in_(query_ids)))
                session.execute(delete(Message).where(Message.message_id.in_(msg_ids)))
            session.execute(
                delete(ChatSession).where(ChatSession.session_id.in_(user_session_ids))
            )
        if user_doc_ids:
            session.execute(delete(Chunk).where(Chunk.doc_id.in_(user_doc_ids)))
            session.execute(delete(Page).where(Page.doc_id.in_(user_doc_ids)))
            session.execute(delete(Document).where(Document.doc_id.in_(user_doc_ids)))

    upload_dir = Path(settings.upload_dir)
    page_images_dir = Path(settings.page_images_dir)
    for did in user_doc_ids:
        _safe_unlink(upload_dir / f"{did}.pdf")
        shutil.rmtree(page_images_dir / did, ignore_errors=True)
    rebuild_keyword_index()

    return {"cleared": True}


@app.get("/evaluation")
def get_evaluation_results(
    _current_user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    """Return the latest evaluation summary and per-question CSV results if present."""
    settings = get_settings()
    results_dir = Path(settings.eval_results_dir)
    summary_path = results_dir / "results_summary.csv"
    detailed_path = results_dir / "results_detailed.csv"

    if not summary_path.is_file() or not detailed_path.is_file():
        return {
            "has_results": False,
            "summary": [],
            "detailed": [],
            "message": "No evaluation results yet. Add sample PDFs to data/samples/ and update eval/questions.csv, then run evaluation.",
        }

    summary_df = pd.read_csv(summary_path).fillna("")
    detailed_df = pd.read_csv(detailed_path).fillna("")
    return {
        "has_results": True,
        "summary": summary_df.to_dict(orient="records"),
        "detailed": detailed_df.to_dict(orient="records"),
    }


@app.post("/evaluation/run")
def trigger_evaluation(
    _current_user: Annotated[User, Depends(get_current_user)],
    body: Annotated[EvalRunRequest | None, Body()] = None,
) -> dict[str, Any]:
    """Run the chunk-size evaluation suite and return summary and detailed results."""
    use_judge = bool(body.use_judge) if body is not None else False
    try:
        detailed_df, summary_df = run_evaluation(use_judge=use_judge)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (AnthropicAPIError, OpenAIAPIError, httpx.HTTPError) as exc:
        logger.warning("Upstream API error during evaluation: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Evaluation failed due to an upstream API or configuration error.",
        ) from exc

    return {
        "has_results": True,
        "summary": summary_df.fillna("").to_dict(orient="records"),
        "detailed": detailed_df.fillna("").to_dict(orient="records"),
    }


@app.post("/documents/{doc_id}/questions")
def create_document_questions(
    doc_id: str,
    body: GenerateQuestionsRequest,
    current_user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    """Generate, verify, and persist study questions for the authenticated user's document."""
    with get_session() as session:
        doc = session.scalar(
            select(Document).where(
                Document.doc_id == doc_id,
                Document.user_id == current_user.user_id,
            )
        )
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")

    try:
        result = generate_questions(
            doc_id,
            user_id=current_user.user_id,
            count=body.count,
            difficulty=body.difficulty,
            language=body.language,
            page_start=body.page_start,
            page_end=body.page_end,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Document not found.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (QuestionGenerationError, AnthropicAPIError, OpenAIAPIError, httpx.HTTPError) as exc:
        logger.warning("Study question generation failed for doc_id=%s: %s", doc_id, exc)
        raise HTTPException(
            status_code=503,
            detail="Could not generate valid study questions right now. Please try again.",
        ) from exc

    return {
        "set_id": result["set_id"],
        "questions": result["questions"],
        "dropped_count": result["dropped_count"],
        "latency_ms": result["latency_ms"],
        "cost_usd": result["cost_usd"],
    }


@app.get("/documents/{doc_id}/question-sets")
def list_document_question_sets(
    doc_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
) -> list[dict[str, Any]]:
    """List previous generated question sets for the authenticated user's document."""
    with get_session() as session:
        doc = session.scalar(
            select(Document).where(
                Document.doc_id == doc_id,
                Document.user_id == current_user.user_id,
            )
        )
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")

        rows = session.scalars(
            select(GeneratedQuestion)
            .where(
                GeneratedQuestion.doc_id == doc_id,
                GeneratedQuestion.user_id == current_user.user_id,
            )
            .order_by(GeneratedQuestion.created_at.desc())
        ).all()

        sets_map: dict[str, dict[str, Any]] = {}
        for row in rows:
            entry = sets_map.get(row.set_id)
            if entry is None:
                sets_map[row.set_id] = {
                    "set_id": row.set_id,
                    "doc_id": row.doc_id,
                    "file_name": doc.file_name,
                    "difficulty": row.difficulty,
                    "language": row.language,
                    "page_start": row.page_start,
                    "page_end": row.page_end,
                    "question_count": 1,
                    "created_at": row.created_at.isoformat() if row.created_at else None,
                }
            else:
                entry["question_count"] += 1
        return list(sets_map.values())


@app.get("/question-sets/{set_id}")
def get_question_set(
    set_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    """Return all questions in a generated question set owned by the current user."""
    with get_session() as session:
        rows = session.execute(
            select(GeneratedQuestion, Document.file_name)
            .join(Document, Document.doc_id == GeneratedQuestion.doc_id)
            .where(
                GeneratedQuestion.set_id == set_id,
                GeneratedQuestion.user_id == current_user.user_id,
            )
            .order_by(GeneratedQuestion.created_at.asc(), GeneratedQuestion.cite_page.asc())
        ).all()

        if not rows:
            raise HTTPException(status_code=404, detail="Question set not found.")

        first_q, file_name = rows[0]
        return {
            "set_id": first_q.set_id,
            "doc_id": first_q.doc_id,
            "file_name": file_name,
            "difficulty": first_q.difficulty,
            "language": first_q.language,
            "page_start": first_q.page_start,
            "page_end": first_q.page_end,
            "created_at": first_q.created_at.isoformat() if first_q.created_at else None,
            "questions": [
                {
                    "question_id": q.question_id,
                    "question": q.question,
                    "answer": q.answer,
                    "cite_page": q.cite_page,
                    "file_name": fname,
                    "difficulty": q.difficulty,
                    "language": q.language,
                }
                for q, fname in rows
            ],
        }


@app.get("/documents/{doc_id}/evaluation")
def get_document_evaluation(
    doc_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    """Return ingestion stage trace, per-page breakdown, consistency check, and query totals."""
    with get_session() as session:
        doc = session.scalar(
            select(Document).where(
                Document.doc_id == doc_id,
                Document.user_id == current_user.user_id,
            )
        )
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")

        stage_order = {
            "upload": 0,
            "validate": 1,
            "extract": 2,
            "ocr": 3,
            "chunk": 4,
            "embed": 5,
            "index": 6,
            "ready": 7,
        }
        event_rows = session.scalars(
            select(IngestionEvent)
            .where(
                IngestionEvent.doc_id == doc_id,
                IngestionEvent.user_id == current_user.user_id,
            )
            .order_by(IngestionEvent.started_at.asc())
        ).all()
        event_rows = sorted(event_rows, key=lambda e: stage_order.get(e.stage, 99))

        stages = [
            {
                "event_id": ev.event_id,
                "stage": ev.stage,
                "status": ev.status,
                "detail": json.loads(ev.detail_json or "{}"),
                "started_at": ev.started_at.isoformat() if ev.started_at else None,
                "ended_at": ev.ended_at.isoformat() if ev.ended_at else None,
                "duration_ms": int(ev.duration_ms),
            }
            for ev in event_rows
        ]

        page_rows = session.scalars(
            select(Page)
            .where(Page.doc_id == doc_id)
            .order_by(Page.page_number.asc())
        ).all()
        chunk_rows = session.execute(
            select(Chunk.chunk_id, Chunk.page_id).where(Chunk.doc_id == doc_id)
        ).all()
        chunk_ids = [str(r.chunk_id) for r in chunk_rows]
        chunks_by_page: dict[int, int] = {}
        for row in chunk_rows:
            chunks_by_page[int(row.page_id)] = chunks_by_page.get(int(row.page_id), 0) + 1

        pages = [
            {
                "page_number": int(p.page_number),
                "char_count": int(p.char_count),
                "needs_ocr": bool(p.needs_ocr),
                "ocr_used": bool(p.ocr_used),
                "ocr_confidence": p.ocr_confidence,
                "low_confidence": bool(p.low_confidence),
                "ocr_error": p.ocr_error,
                "chunk_count": int(chunks_by_page.get(int(p.page_id), 0)),
            }
            for p in page_rows
        ]

        user_traces = session.scalars(
            select(QueryTrace).where(QueryTrace.user_id == current_user.user_id)
        ).all()
        doc_traces = [
            t for t in user_traces if doc_id in json.loads(t.doc_ids_json or "[]")
        ]
        totals = _compute_trace_totals(doc_traces)

        sqlite_count = len(chunk_ids)
        doc_summary = {
            "doc_id": doc.doc_id,
            "file_name": doc.file_name,
            "status": doc.status,
            "page_count": int(doc.page_count),
            "chunk_count": sqlite_count,
            "ocr_pages_count": sum(1 for p in pages if p["ocr_used"]),
            "low_confidence_pages_count": sum(1 for p in pages if p["low_confidence"]),
            "uploaded_at": doc.uploaded_at.isoformat() if doc.uploaded_at else None,
        }

    chroma_count = count_chroma_chunks(chunk_ids)
    consistency = {
        "chroma": chroma_count,
        "sqlite": sqlite_count,
        "match": chroma_count == sqlite_count,
    }
    return {
        "document": doc_summary,
        "stages": stages,
        "pages": pages,
        "consistency": consistency,
        "totals": totals,
    }


@app.get("/documents/{doc_id}/queries")
def get_document_queries(
    doc_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
    limit: int = 20,
) -> dict[str, Any]:
    """Return recent query traces involving doc_id for the authenticated user."""
    bounded_limit = max(1, min(200, int(limit)))
    with get_session() as session:
        doc = session.scalar(
            select(Document).where(
                Document.doc_id == doc_id,
                Document.user_id == current_user.user_id,
            )
        )
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")

        all_traces = session.scalars(
            select(QueryTrace)
            .where(QueryTrace.user_id == current_user.user_id)
            .order_by(QueryTrace.created_at.desc())
        ).all()
        matching = [
            t for t in all_traces if doc_id in json.loads(t.doc_ids_json or "[]")
        ]
        totals = _compute_trace_totals(matching)
        limited = matching[:bounded_limit]
        return {
            "traces": [_serialize_query_trace(t) for t in limited],
            "totals": totals,
        }


@app.get("/queries/{trace_id}")
def get_query_trace(
    trace_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    """Return one full query trace owned by the authenticated user."""
    with get_session() as session:
        trace = session.scalar(
            select(QueryTrace).where(
                QueryTrace.trace_id == trace_id,
                QueryTrace.user_id == current_user.user_id,
            )
        )
        if trace is None:
            raise HTTPException(status_code=404, detail="Query trace not found.")
        return _serialize_query_trace(trace, include_retrieval=True)
