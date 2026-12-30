"""RQ background job queue helpers for asynchronous PDF ingestion."""

from typing import Any

from redis import Redis
from rq import Queue
from rq.exceptions import NoSuchJobError
from rq.job import Job

from app.config import get_settings

_STATUS_MAP = {
    "queued": "queued",
    "deferred": "queued",
    "scheduled": "queued",
    "started": "started",
    "finished": "finished",
    "failed": "failed",
    "stopped": "failed",
    "canceled": "failed",
}

_override_connection: Any | None = None
_override_is_async: bool | None = None


def configure_worker(
    *,
    connection: Any | None = None,
    is_async: bool | None = None,
) -> None:
    """Configure an injectable Redis connection and async flag (used in tests)."""
    global _override_connection, _override_is_async
    _override_connection = connection
    _override_is_async = is_async


def get_redis_connection() -> Any:
    """Return the configured Redis connection (or injected test connection)."""
    if _override_connection is not None:
        return _override_connection
    return Redis.from_url(get_settings().redis_url)


def get_ingest_queue(
    *,
    connection: Any | None = None,
    is_async: bool | None = None,
) -> Queue:
    """Return the RQ Queue named 'ingest' (or RQ_QUEUE_NAME)."""
    settings = get_settings()
    conn = get_redis_connection() if connection is None else connection
    resolved_async = (
        True
        if (_override_is_async is None and is_async is None)
        else (is_async if is_async is not None else _override_is_async)
    )
    return Queue(settings.rq_queue_name, connection=conn, is_async=bool(resolved_async))


def enqueue_ingest_job(
    path: str,
    file_name: str,
    *,
    doc_id: str,
    user_id: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    connection: Any | None = None,
    is_async: bool | None = None,
) -> Job:
    """Enqueue index_document on the 'ingest' queue and attach owner metadata."""
    queue = get_ingest_queue(connection=connection, is_async=is_async)
    job = queue.enqueue(
        "app.ingest.index_document",
        path,
        file_name,
        doc_id=doc_id,
        user_id=user_id,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        cleanup_source=True,
        meta={"user_id": str(user_id), "doc_id": str(doc_id)},
    )
    return job


def _extract_safe_error(job: Job) -> str | None:
    """Return a concise single-line error message from a failed RQ job."""
    exc_info = getattr(job, "exc_info", None)
    if not exc_info:
        return None
    lines = [line.strip() for line in str(exc_info).splitlines() if line.strip()]
    return lines[-1] if lines else "Background indexing failed."


def get_job_status(
    job_id: str,
    *,
    connection: Any | None = None,
) -> dict[str, Any] | None:
    """Fetch normalized job status ('queued'|'started'|'finished'|'failed') and metadata."""
    conn = get_redis_connection() if connection is None else connection
    try:
        job = Job.fetch(job_id, connection=conn)
    except NoSuchJobError:
        return None

    raw_status = job.get_status(refresh=True)
    status_str = raw_status.value if hasattr(raw_status, "value") else str(raw_status)
    normalized = _STATUS_MAP.get(status_str.lower(), "queued")
    return {
        "job_id": job.id,
        "status": normalized,
        "error": _extract_safe_error(job) if normalized == "failed" else None,
        "doc_id": (job.meta or {}).get("doc_id"),
        "user_id": (job.meta or {}).get("user_id"),
    }
