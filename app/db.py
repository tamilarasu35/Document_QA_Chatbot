"""SQLite database models and session management."""

import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Engine,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    create_engine,
    event,
    inspect,
    select,
    text,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
    sessionmaker,
)

from app.config import get_settings


class Base(DeclarativeBase):
    """Base declarative class for SQLAlchemy ORM models."""


class User(Base):
    """Registered user account."""

    __tablename__ = "users"

    user_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )

    documents: Mapped[list["Document"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    chat_sessions: Mapped[list["ChatSession"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class Document(Base):
    """Uploaded PDF document metadata and indexing status."""

    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("user_id", "sha256", name="uq_documents_user_sha256"),
    )

    doc_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    user_id: Mapped[str | None] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("users.user_id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    file_name: Mapped[str] = mapped_column(String(255), nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    file_size_kb: Mapped[int] = mapped_column(Integer, nullable=False)
    page_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="processing")
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    uploaded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )

    user: Mapped[User | None] = relationship(back_populates="documents")
    pages: Mapped[list["Page"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )
    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


class Page(Base):
    """Extracted page metadata for a document."""

    __tablename__ = "pages"

    page_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    doc_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False), ForeignKey("documents.doc_id", ondelete="CASCADE"), nullable=False
    )
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    char_count: Mapped[int] = mapped_column(Integer, nullable=False)
    needs_ocr: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    ocr_used: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    ocr_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    low_confidence: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    ocr_error: Mapped[str | None] = mapped_column(Text, nullable=True)

    document: Mapped[Document] = relationship(back_populates="pages")
    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="page", cascade="all, delete-orphan"
    )


class Chunk(Base):
    """Text chunk linked to a document, page, and Chroma vector."""

    __tablename__ = "chunks"

    chunk_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    doc_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False), ForeignKey("documents.doc_id", ondelete="CASCADE"), nullable=False
    )
    page_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("pages.page_id", ondelete="CASCADE"), nullable=False
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    char_start: Mapped[int] = mapped_column(Integer, nullable=False)
    char_end: Mapped[int] = mapped_column(Integer, nullable=False)
    vector_id: Mapped[str] = mapped_column(String(255), nullable=False)

    document: Mapped[Document] = relationship(back_populates="chunks")
    page: Mapped[Page] = relationship(back_populates="chunks")
    retrievals: Mapped[list["Retrieval"]] = relationship(
        back_populates="chunk", cascade="all, delete-orphan"
    )


class ChatSession(Base):
    """Chat conversation session."""

    __tablename__ = "chat_sessions"

    session_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    user_id: Mapped[str | None] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("users.user_id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False, default="New chat")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )

    user: Mapped[User | None] = relationship(back_populates="chat_sessions")
    messages: Mapped[list["Message"]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )


class Message(Base):
    """Chat message belonging to a session."""

    __tablename__ = "messages"

    message_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    session_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("chat_sessions.session_id", ondelete="CASCADE"),
        nullable=False,
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    feedback: Mapped[str] = mapped_column(String(10), nullable=False, default="none")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )

    session: Mapped[ChatSession] = relationship(back_populates="messages")
    query_log: Mapped["QueryLog | None"] = relationship(
        back_populates="message", cascade="all, delete-orphan", uselist=False
    )


class QueryLog(Base):
    """Metrics and refusal audit record for a RAG query."""

    __tablename__ = "query_logs"

    query_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    message_id: Mapped[str | None] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("messages.message_id", ondelete="CASCADE"),
        nullable=True,
    )
    question: Mapped[str] = mapped_column(Text, nullable=False)
    top_k: Mapped[int] = mapped_column(Integer, nullable=False)
    best_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    refused: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    route_used: Mapped[str] = mapped_column(String(20), nullable=False, default="qa")
    batches_used: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    message: Mapped[Message | None] = relationship(back_populates="query_log")
    retrievals: Mapped[list["Retrieval"]] = relationship(
        back_populates="query_log", cascade="all, delete-orphan"
    )


class Summary(Base):
    """Cached whole-document summary keyed by doc_id, user_id, content_hash, and language."""

    __tablename__ = "summaries"

    summary_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    doc_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("documents.doc_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[str | None] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("users.user_id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    content_hash: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    language: Mapped[str] = mapped_column(String(16), nullable=False, default="en")
    text: Mapped[str] = mapped_column(Text, nullable=False)
    citations_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )


class GeneratedQuestion(Base):
    """Study question generated from a document (grouped into sets by set_id)."""

    __tablename__ = "generated_questions"

    question_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    set_id: Mapped[str] = mapped_column(Uuid(as_uuid=False), nullable=False, index=True)
    doc_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("documents.doc_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[str | None] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("users.user_id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    page_start: Mapped[int | None] = mapped_column(Integer, nullable=True)
    page_end: Mapped[int | None] = mapped_column(Integer, nullable=True)
    difficulty: Mapped[str] = mapped_column(String(20), nullable=False, default="medium")
    language: Mapped[str] = mapped_column(String(16), nullable=False, default="en")
    question: Mapped[str] = mapped_column(Text, nullable=False)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    cite_page: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )


class IngestionEvent(Base):
    """Per-stage processing trace recorded during document ingestion."""

    __tablename__ = "ingestion_events"

    event_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    doc_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("documents.doc_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[str | None] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("users.user_id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    stage: Mapped[str] = mapped_column(String(30), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    detail_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )
    ended_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )
    duration_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)


class QueryTrace(Base):
    """Full execution and retrieval trace for each /ask query."""

    __tablename__ = "query_traces"

    trace_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    user_id: Mapped[str | None] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("users.user_id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    doc_ids_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    question: Mapped[str] = mapped_column(Text, nullable=False)
    route_used: Mapped[str] = mapped_column(String(20), nullable=False, default="qa")
    intent: Mapped[str] = mapped_column(String(20), nullable=False, default="qa")
    retrieval_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    refused: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    refusal_reason: Mapped[str | None] = mapped_column(String(40), nullable=True)
    answer_chars: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )


class Retrieval(Base):
    """Retrieved chunk rank and score for a query log entry."""

    __tablename__ = "retrievals"

    retrieval_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    query_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False), ForeignKey("query_logs.query_id", ondelete="CASCADE"), nullable=False
    )
    chunk_id: Mapped[str] = mapped_column(
        String(255), ForeignKey("chunks.chunk_id", ondelete="CASCADE"), nullable=False
    )
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)

    query_log: Mapped[QueryLog] = relationship(back_populates="retrievals")
    chunk: Mapped[Chunk] = relationship(back_populates="retrievals")


_ENGINE_LOCK = threading.Lock()
_ENGINES: dict[str, Engine] = {}
_INITIALIZED_URLS: set[str] = set()


def _enable_sqlite_pragmas(engine: Engine, is_memory: bool) -> None:
    """Enable SQLite foreign keys, busy timeout, and WAL journal mode."""

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection: Any, _connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA busy_timeout=30000")
        if not is_memory:
            cursor.execute("PRAGMA journal_mode=WAL")
        cursor.close()


def _ensure_sqlite_parent_dir(database_url: str) -> None:
    """Create the parent directory when using a file-backed SQLite URL."""
    prefix = "sqlite:///"
    if database_url.startswith(prefix) and not database_url.endswith(":memory:"):
        db_file = Path(database_url[len(prefix) :])
        if db_file.parent and str(db_file.parent) != ".":
            db_file.parent.mkdir(parents=True, exist_ok=True)


def get_engine(database_url: str | None = None) -> Engine:
    """Return a cached SQLAlchemy Engine for the configured or provided database URL."""
    resolved_url = get_settings().database_url if database_url is None else database_url
    with _ENGINE_LOCK:
        engine = _ENGINES.get(resolved_url)
        if engine is not None:
            return engine
        _ensure_sqlite_parent_dir(resolved_url)
        is_sqlite = resolved_url.startswith("sqlite")
        is_memory = resolved_url.endswith(":memory:")
        connect_args = (
            {"check_same_thread": False, "timeout": 30} if is_sqlite else {}
        )
        engine = create_engine(resolved_url, future=True, connect_args=connect_args)
        if is_sqlite:
            _enable_sqlite_pragmas(engine, is_memory)
        _ENGINES[resolved_url] = engine
        return engine


def _migrate_pages_table(engine: Engine) -> None:
    """Add OCR metadata columns to existing `pages` tables if they are missing."""
    inspector = inspect(engine)
    if "pages" not in inspector.get_table_names():
        return
    existing_columns = {col["name"] for col in inspector.get_columns("pages")}
    migrations = [
        ("ocr_used", "ALTER TABLE pages ADD COLUMN ocr_used BOOLEAN NOT NULL DEFAULT 0"),
        ("ocr_confidence", "ALTER TABLE pages ADD COLUMN ocr_confidence FLOAT"),
        ("low_confidence", "ALTER TABLE pages ADD COLUMN low_confidence BOOLEAN NOT NULL DEFAULT 0"),
        ("ocr_error", "ALTER TABLE pages ADD COLUMN ocr_error TEXT"),
    ]
    with engine.begin() as conn:
        for column_name, ddl in migrations:
            if column_name not in existing_columns:
                conn.execute(text(ddl))


def _migrate_auth_columns(engine: Engine) -> None:
    """Add user_id to documents/chat_sessions and migrate documents unique constraint to (user_id, sha256)."""
    inspector = inspect(engine)
    table_names = set(inspector.get_table_names())

    if "chat_sessions" in table_names:
        session_cols = {col["name"] for col in inspector.get_columns("chat_sessions")}
        if "user_id" not in session_cols:
            with engine.begin() as conn:
                conn.execute(text("ALTER TABLE chat_sessions ADD COLUMN user_id UUID"))

    if "documents" in table_names:
        doc_cols = {col["name"] for col in inspector.get_columns("documents")}
        if "user_id" not in doc_cols:
            with engine.connect() as conn:
                conn.execute(text("PRAGMA foreign_keys=OFF"))
                trans = conn.begin()
                try:
                    conn.execute(
                        text(
                            """
                            CREATE TABLE documents_new (
                                doc_id UUID NOT NULL PRIMARY KEY,
                                user_id UUID REFERENCES users(user_id) ON DELETE CASCADE,
                                file_name VARCHAR(255) NOT NULL,
                                sha256 VARCHAR(64) NOT NULL,
                                file_size_kb INTEGER NOT NULL,
                                page_count INTEGER NOT NULL,
                                status VARCHAR(20) NOT NULL,
                                error_message TEXT,
                                uploaded_at DATETIME NOT NULL,
                                CONSTRAINT uq_documents_user_sha256 UNIQUE (user_id, sha256)
                            )
                            """
                        )
                    )
                    conn.execute(
                        text(
                            """
                            INSERT INTO documents_new
                                (doc_id, user_id, file_name, sha256, file_size_kb, page_count, status, error_message, uploaded_at)
                            SELECT
                                doc_id, NULL, file_name, sha256, file_size_kb, page_count, status, error_message, uploaded_at
                            FROM documents
                            """
                        )
                    )
                    conn.execute(text("DROP TABLE documents"))
                    conn.execute(text("ALTER TABLE documents_new RENAME TO documents"))
                    conn.execute(
                        text("CREATE INDEX IF NOT EXISTS ix_documents_user_id ON documents (user_id)")
                    )
                    trans.commit()
                except Exception:
                    trans.rollback()
                    raise
                finally:
                    conn.execute(text("PRAGMA foreign_keys=ON"))


def _migrate_query_logs_table(engine: Engine) -> None:
    """Add Phase 21 routing/batch columns to existing `query_logs` tables if missing."""
    inspector = inspect(engine)
    if "query_logs" not in inspector.get_table_names():
        return
    existing_cols = {col["name"] for col in inspector.get_columns("query_logs")}
    migrations = [
        ("route_used", "ALTER TABLE query_logs ADD COLUMN route_used VARCHAR(20) NOT NULL DEFAULT 'qa'"),
        ("batches_used", "ALTER TABLE query_logs ADD COLUMN batches_used INTEGER NOT NULL DEFAULT 0"),
    ]
    with engine.begin() as conn:
        for col_name, ddl in migrations:
            if col_name not in existing_cols:
                conn.execute(text(ddl))


def init_db(database_url: str | None = None) -> Engine:
    """Initialize database tables once per URL and return the SQLAlchemy Engine."""
    resolved_url = get_settings().database_url if database_url is None else database_url
    engine = get_engine(resolved_url)
    with _ENGINE_LOCK:
        if resolved_url not in _INITIALIZED_URLS:
            Base.metadata.create_all(engine)
            _migrate_pages_table(engine)
            _migrate_auth_columns(engine)
            _migrate_query_logs_table(engine)
            _INITIALIZED_URLS.add(resolved_url)
    return engine


def get_session_factory(database_url: str | None = None) -> sessionmaker[Session]:
    """Return a configured SQLAlchemy sessionmaker bound to the database engine."""
    engine = init_db(database_url)
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


@contextmanager
def get_session(database_url: str | None = None) -> Iterator[Session]:
    """Provide a transactional SQLAlchemy Session context manager."""
    factory = get_session_factory(database_url)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def delete_documents_by_file_name(
    file_name: str,
    *,
    user_id: str | None = None,
    database_url: str | None = None,
) -> int:
    """Delete all document rows (and cascaded pages/chunks) matching file_name and optional user_id."""
    with get_session(database_url) as session:
        stmt = select(Document).where(Document.file_name == file_name)
        if user_id is not None:
            stmt = stmt.where(Document.user_id == user_id)
        docs = session.scalars(stmt).all()
        count = len(docs)
        for doc in docs:
            session.delete(doc)
        return count
