"""Vector and hybrid (BM25 + vector RRF) retrieval with optional CrossEncoder reranking."""

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app import embeddings
from app.config import get_settings
from app.keyword_index import KeywordIndex, get_keyword_index
from app.vector_store import query as vector_query

_RERANKER_LOCK = threading.Lock()
_RERANKERS: dict[str, Any] = {}


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict[str, Any]]],
    *,
    k: int = 60,
) -> dict[str, float]:
    """Merge multiple ranked hit lists using Reciprocal Rank Fusion: sum(1 / (k + rank))."""
    scores: dict[str, float] = {}
    for hits in ranked_lists:
        for rank, hit in enumerate(hits, start=1):
            chunk_id = str(hit.get("chunk_id") or "")
            if not chunk_id:
                continue
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return scores


def _get_cross_encoder(model_name: str) -> Any:
    """Lazily load and cache a sentence-transformers CrossEncoder reranker."""
    with _RERANKER_LOCK:
        cached = _RERANKERS.get(model_name)
        if cached is not None:
            return cached
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers must be installed when RERANK_ENABLED=true."
            ) from exc
        model = CrossEncoder(model_name)
        _RERANKERS[model_name] = model
        return model


def _apply_reranker(
    question: str,
    candidates: list[dict[str, Any]],
    *,
    model_name: str,
    reranker: Any | None = None,
) -> list[dict[str, Any]]:
    """Score candidates with a CrossEncoder and sort descending by rerank_score."""
    if not candidates:
        return []
    model = _get_cross_encoder(model_name) if reranker is None else reranker
    pairs = [(question, str(hit["text"])) for hit in candidates]
    raw_scores = model.predict(pairs)
    reranked: list[dict[str, Any]] = []
    for hit, score_val in zip(candidates, raw_scores, strict=False):
        r_score = float(score_val)
        updated = dict(hit)
        updated["rerank_score"] = r_score
        updated["score"] = r_score
        reranked.append(updated)
    reranked.sort(key=lambda h: float(h["rerank_score"]), reverse=True)
    return reranked


def retrieve(
    question: str,
    k: int | None = None,
    file_name: str | None = None,
    mode: str | None = None,
    *,
    user_id: str | None = None,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    persist_dir: str | Path | None = None,
    collection_name: str | None = None,
    keyword_index: KeywordIndex | None = None,
    reranker: Any | None = None,
) -> list[dict[str, Any]]:
    """Retrieve top-k chunks via vector or hybrid (BM25 + vector RRF) search and optional reranking."""
    if not question.strip():
        return []

    settings = get_settings()
    resolved_k = settings.top_k if k is None else k
    if resolved_k <= 0:
        return []

    resolved_mode = (settings.retrieval_mode if mode is None else mode).strip().lower()
    if resolved_mode not in {"vector", "hybrid"}:
        raise ValueError(f"Unsupported retrieval mode '{resolved_mode}'. Use 'vector' or 'hybrid'.")

    candidate_k = max(settings.candidate_k, resolved_k)
    embedder = embeddings.embed_texts if embed_fn is None else embed_fn
    query_vector = embedder([question])[0]

    vec_k = candidate_k if (resolved_mode == "hybrid" or settings.rerank_enabled) else resolved_k
    raw_vec_hits = vector_query(
        query_vector,
        k=vec_k,
        file_name=file_name,
        user_id=user_id,
        persist_dir=persist_dir,
        collection_name=collection_name,
    )
    vec_hits: list[dict[str, Any]] = [
        {
            "chunk_id": str(hit.get("chunk_id") or ""),
            "text": hit["text"],
            "file_name": hit["file_name"],
            "page_number": int(hit["page_number"]),
            "vector_score": 1.0 - float(hit["distance"]),
            "bm25_score": 0.0,
            "rerank_score": None,
            "rrf_score": None,
            "score": 1.0 - float(hit["distance"]),
        }
        for hit in raw_vec_hits
    ]
    vec_hits.sort(key=lambda h: float(h["vector_score"]), reverse=True)

    if resolved_mode == "vector":
        candidates = vec_hits
    else:
        kw_index = get_keyword_index() if keyword_index is None else keyword_index
        bm25_hits = kw_index.search(
            question,
            k=candidate_k,
            file_name=file_name,
            user_id=user_id,
        )
        rrf_scores = reciprocal_rank_fusion([vec_hits, bm25_hits], k=settings.rrf_k)

        merged: dict[str, dict[str, Any]] = {}
        for hit in vec_hits:
            cid = str(hit["chunk_id"])
            if not cid:
                continue
            merged[cid] = dict(hit)

        for hit in bm25_hits:
            cid = str(hit["chunk_id"])
            if not cid:
                continue
            if cid in merged:
                merged[cid]["bm25_score"] = float(hit["bm25_score"])
            else:
                merged[cid] = {
                    "chunk_id": cid,
                    "text": hit["text"],
                    "file_name": hit["file_name"],
                    "page_number": int(hit["page_number"]),
                    "vector_score": 0.0,
                    "bm25_score": float(hit["bm25_score"]),
                    "rerank_score": None,
                    "rrf_score": None,
                    "score": 0.0,
                }

        candidates = []
        for cid, entry in merged.items():
            entry["rrf_score"] = float(rrf_scores.get(cid, 0.0))
            entry["score"] = float(entry["vector_score"])
            candidates.append(entry)

        candidates.sort(
            key=lambda h: (
                float(h["rrf_score"] or 0.0),
                float(h["vector_score"]),
                float(h["bm25_score"]),
            ),
            reverse=True,
        )

    if settings.rerank_enabled:
        candidates = _apply_reranker(
            question,
            candidates,
            model_name=settings.rerank_model,
            reranker=reranker,
        )

    return candidates[:resolved_k]
