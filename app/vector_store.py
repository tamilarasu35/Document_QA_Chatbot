"""ChromaDB vector store client and operations."""

import threading
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection

from app.config import get_settings

_CHROMA_LOCK = threading.Lock()
_CLIENTS: dict[str, Any] = {}


def get_collection(
    persist_dir: str | Path | None = None,
    collection_name: str | None = None,
) -> Collection:
    """Return the persistent ChromaDB collection configured for cosine similarity."""
    settings = get_settings()
    resolved_dir = Path(settings.chroma_dir if persist_dir is None else persist_dir)
    resolved_dir.mkdir(parents=True, exist_ok=True)
    resolved_name = settings.chroma_collection if collection_name is None else collection_name
    client_key = str(resolved_dir.resolve())

    client = _CLIENTS.get(client_key)
    if client is None:
        client = chromadb.PersistentClient(path=client_key)
        _CLIENTS[client_key] = client
    return client.get_or_create_collection(
        name=resolved_name,
        metadata={"hnsw:space": "cosine"},
    )


def add_chunks(
    chunks: list[dict[str, Any]],
    vectors: list[list[float]],
    *,
    persist_dir: str | Path | None = None,
    collection_name: str | None = None,
) -> None:
    """Store chunk texts, metadata, and embedding vectors in ChromaDB."""
    if not chunks:
        return
    if len(chunks) != len(vectors):
        raise ValueError(
            f"Mismatch between chunks ({len(chunks)}) and vectors ({len(vectors)})."
        )

    with _CHROMA_LOCK:
        collection = get_collection(persist_dir=persist_dir, collection_name=collection_name)
        collection.upsert(
            ids=[str(c["chunk_id"]) for c in chunks],
            documents=[str(c["text"]) for c in chunks],
            embeddings=vectors,
            metadatas=[
                {
                    "file_name": str(c["file_name"]),
                    "page_number": int(c["page_number"]),
                    "chunk_index": int(c.get("chunk_index", 0)),
                }
                for c in chunks
            ],
        )


def query(
    vector: list[float],
    k: int = 5,
    file_name: str | None = None,
    *,
    persist_dir: str | Path | None = None,
    collection_name: str | None = None,
) -> list[dict[str, Any]]:
    """Query the top-k closest chunks for a vector, optionally filtered by file_name."""
    with _CHROMA_LOCK:
        collection = get_collection(persist_dir=persist_dir, collection_name=collection_name)
        total = collection.count()
        if total == 0 or k <= 0:
            return []

        n_results = min(k, total)
        where_filter = {"file_name": file_name} if file_name else None

        result = collection.query(
            query_embeddings=[vector],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

    ids = (result.get("ids") or [[]])[0]
    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]

    hits: list[dict[str, Any]] = []
    for chunk_id, doc_text, meta, dist in zip(ids, documents, metadatas, distances):
        hits.append(
            {
                "chunk_id": chunk_id,
                "text": doc_text,
                "file_name": meta["file_name"],
                "page_number": int(meta["page_number"]),
                "distance": float(dist),
            }
        )
    return hits


def delete_by_file_name(
    file_name: str,
    *,
    persist_dir: str | Path | None = None,
    collection_name: str | None = None,
) -> int:
    """Delete all vectors belonging to file_name from ChromaDB and return removed count."""
    with _CHROMA_LOCK:
        collection = get_collection(persist_dir=persist_dir, collection_name=collection_name)
        existing = collection.get(where={"file_name": file_name}, include=[])
        existing_ids = existing.get("ids") or []
        if not existing_ids:
            return 0
        collection.delete(where={"file_name": file_name})
        return len(existing_ids)
