"""FastAPI application entry point for DocQA."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import Any, Literal
import uuid

from anthropic import APIError as AnthropicAPIError
from fastapi import Body, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from openai import APIError as OpenAIAPIError
from pydantic import BaseModel, field_validator
from sqlalchemy import func, select

from app.answer import ask
from app.config import get_settings
from app.db import ChatSession, Chunk, Document, Message, QueryLog, Retrieval, get_session, init_db
from app.ingest import PdfValidationError, index_document
from app.vector_store import delete_by_file_name

logger = logging.getLogger(__name__)


def _safe_unlink(path: Path) -> None:
    """Remove a temporary file without failing on transient Windows file locks."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.debug("Could not immediately remove temporary file %s", path)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize SQLite tables and upload directory on application startup."""
    settings = get_settings()
    Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
    init_db()
    yield


app = FastAPI(title="DocQA API", version="0.1.0", lifespan=lifespan)


class SessionCreateRequest(BaseModel):
    """Optional payload for creating a chat session."""

    title: str = "New chat"


class AskRequest(BaseModel):
    """Request body for asking a question against indexed documents."""

    session_id: str
    question: str
    file_name: str | None = None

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


@app.post("/documents")
async def upload_document(file: UploadFile = File(...)) -> dict[str, Any]:
    """Upload, validate, and index a PDF document."""
    settings = get_settings()
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)

    original_name = Path(file.filename or "upload.pdf").name
    temp_path = upload_dir / f"{uuid.uuid4()}_{original_name}"

    try:
        content = await file.read()
        temp_path.write_bytes(content)
        result = index_document(temp_path, original_name)
    except PdfValidationError as exc:
        _safe_unlink(temp_path)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await file.close()

    if result.get("duplicate"):
        _safe_unlink(temp_path)
        return {
            "doc_id": result["doc_id"],
            "file_name": result["file_name"],
            "page_count": result["page_count"],
            "status": result["status"],
            "duplicate": True,
        }

    if result.get("status") == "failed":
        _safe_unlink(temp_path)
        logger.error(
            "Document indexing failed for '%s': %s",
            original_name,
            result.get("error_message"),
        )
        raise HTTPException(
            status_code=503,
            detail="Document indexing is temporarily unavailable due to an upstream embedding or configuration error.",
        )

    return {
        "doc_id": result["doc_id"],
        "file_name": result["file_name"],
        "page_count": result["page_count"],
        "status": result["status"],
        "duplicate": False,
    }


@app.get("/documents")
def list_documents() -> list[dict[str, Any]]:
    """List indexed documents with status, page count, chunk count, and upload timestamp."""
    with get_session() as session:
        rows = session.execute(
            select(Document, func.count(Chunk.chunk_id))
            .outerjoin(Chunk, Chunk.doc_id == Document.doc_id)
            .group_by(Document.doc_id)
            .order_by(Document.uploaded_at.desc())
        ).all()

        return [
            {
                "doc_id": doc.doc_id,
                "file_name": doc.file_name,
                "status": doc.status,
                "page_count": doc.page_count,
                "chunk_count": int(chunk_count or 0),
                "uploaded_at": doc.uploaded_at.isoformat() if doc.uploaded_at else None,
            }
            for doc, chunk_count in rows
        ]


@app.delete("/documents/{doc_id}")
def remove_document(doc_id: str) -> dict[str, Any]:
    """Delete a document, its Chroma vectors, and its SQLite rows."""
    settings = get_settings()
    with get_session() as session:
        doc = session.get(Document, doc_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")

        file_name = doc.file_name
        other_with_same_name = session.scalar(
            select(func.count(Document.doc_id)).where(
                Document.file_name == file_name,
                Document.doc_id != doc_id,
            )
        )
        if not other_with_same_name:
            delete_by_file_name(file_name)

        session.delete(doc)

    upload_dir = Path(settings.upload_dir)
    if upload_dir.exists():
        suffix = f"_{file_name}"
        for stored_file in upload_dir.iterdir():
            if stored_file.is_file() and stored_file.name.endswith(suffix):
                stored_file.unlink(missing_ok=True)

    return {"deleted": True, "doc_id": doc_id}


@app.post("/sessions")
def create_session(
    body: SessionCreateRequest | None = Body(default=None),
) -> dict[str, Any]:
    """Create a new chat session and return its session_id."""
    title = body.title.strip() if body and body.title.strip() else "New chat"
    with get_session() as session:
        chat_session = ChatSession(title=title)
        session.add(chat_session)
        session.flush()
        return {
            "session_id": chat_session.session_id,
            "title": chat_session.title,
            "created_at": chat_session.created_at.isoformat(),
        }


@app.post("/ask")
def ask_question(body: AskRequest) -> dict[str, Any]:
    """Persist a user question, run RAG with refusal/citations, and log the result."""
    settings = get_settings()

    with get_session() as session:
        chat_session = session.get(ChatSession, body.session_id)
        if chat_session is None:
            raise HTTPException(status_code=404, detail="Chat session not found.")

    try:
        result = ask(body.question, file_name=body.file_name)
    except (ValueError, AnthropicAPIError, OpenAIAPIError) as exc:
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
            top_k=settings.top_k,
            best_score=result["best_score"],
            refused=result["refused"],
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

        message_id = assistant_message.message_id

    excerpt_limit = settings.source_excerpt_chars
    return {
        "message_id": message_id,
        "answer": result["answer"],
        "refused": result["refused"],
        "citations": [
            {
                "file_name": c["file_name"],
                "page_number": c["page_number"],
            }
            for c in result["citations"]
        ],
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
        "latency_ms": result["latency_ms"],
        "cost_usd": result["cost_usd"],
    }


@app.post("/messages/{message_id}/feedback")
def update_feedback(message_id: str, body: FeedbackRequest) -> dict[str, str]:
    """Update thumbs up/down/none feedback for a chat message."""
    with get_session() as session:
        message = session.get(Message, message_id)
        if message is None:
            raise HTTPException(status_code=404, detail="Message not found.")
        message.feedback = body.feedback
        session.flush()
        return {"message_id": message.message_id, "feedback": message.feedback}


@app.get("/sessions/{session_id}/messages")
def get_session_messages(session_id: str) -> list[dict[str, Any]]:
    """Return ordered message history for a chat session."""
    with get_session() as session:
        chat_session = session.get(ChatSession, session_id)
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

