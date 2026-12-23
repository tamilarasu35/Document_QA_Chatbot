"""Top-k vector retrieval and similarity scoring."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.embeddings import embed_texts
from app.vector_store import query as vector_query


def retrieve(
    question: str,
    k: int | None = None,
    file_name: str | None = None,
    *,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    persist_dir: str | Path | None = None,
    collection_name: str | None = None,
) -> list[dict[str, Any]]:
    """Embed a question and return top-k matching chunks with similarity scores."""
    if not question.strip():
        return []

    settings = get_settings()
    resolved_k = settings.top_k if k is None else k
    embedder = embed_texts if embed_fn is None else embed_fn
    query_vector = embedder([question])[0]

    raw_hits = vector_query(
        query_vector,
        k=resolved_k,
        file_name=file_name,
        persist_dir=persist_dir,
        collection_name=collection_name,
    )

    hits: list[dict[str, Any]] = [
        {
            "chunk_id": hit.get("chunk_id"),
            "text": hit["text"],
            "file_name": hit["file_name"],
            "page_number": int(hit["page_number"]),
            "score": 1.0 - float(hit["distance"]),
        }
        for hit in raw_hits
    ]
    hits.sort(key=lambda h: float(h["score"]), reverse=True)
    return hits
