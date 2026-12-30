"""Unicode-safe BM25 keyword index over document chunks using rank_bm25."""

import math
import threading
import unicodedata
from typing import Any

from rank_bm25 import BM25Okapi
from sqlalchemy import select

from app.db import Chunk, Document, Page, get_session


def tokenize(text: str) -> list[str]:
    """Lowercase text and split on whitespace/punctuation without using regex \\w.

    Uses Unicode general categories so combining marks (such as Tamil vowel signs
    and virama/pulli) remain attached to their base letters inside a single token.
    """
    if not text:
        return []

    lowered = text.lower()
    tokens: list[str] = []
    current: list[str] = []

    for ch in lowered:
        category = unicodedata.category(ch)
        if category[0] in ("L", "M", "N"):
            current.append(ch)
        elif current:
            tokens.append("".join(current))
            current = []

    if current:
        tokens.append("".join(current))
    return tokens


class KeywordIndex:
    """In-memory BM25 index supporting optional file_name and user_id filters."""

    def __init__(self, chunks: list[dict[str, Any]] | None = None) -> None:
        self._lock = threading.Lock()
        self._chunks: list[dict[str, Any]] = []
        self._tokenized: list[list[str]] = []
        self._bm25: BM25Okapi | None = None
        if chunks:
            self.rebuild(chunks)

    def rebuild(self, chunks: list[dict[str, Any]]) -> int:
        """Rebuild the BM25 index from a list of chunk dictionaries."""
        entries: list[dict[str, Any]] = []
        tokenized: list[list[str]] = []
        for chunk in chunks:
            text = str(chunk.get("text", ""))
            tokens = tokenize(text)
            if not tokens:
                continue
            entries.append(
                {
                    "chunk_id": str(chunk["chunk_id"]),
                    "file_name": str(chunk["file_name"]),
                    "page_number": int(chunk["page_number"]),
                    "text": text,
                    "user_id": chunk.get("user_id"),
                }
            )
            tokenized.append(tokens)

        bm25 = BM25Okapi(tokenized) if tokenized else None
        if bm25 is not None:
            # Ensure positive IDF even on tiny corpora (e.g., N=2, df=1 where standard log((N-df+0.5)/(df+0.5)) == 0).
            n_docs = len(tokenized)
            doc_freqs: dict[str, int] = {}
            for doc_tokens in tokenized:
                for term in set(doc_tokens):
                    doc_freqs[term] = doc_freqs.get(term, 0) + 1
            for term, freq in doc_freqs.items():
                if bm25.idf.get(term, 0.0) <= 0.0:
                    bm25.idf[term] = math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
        with self._lock:
            self._chunks = entries
            self._tokenized = tokenized
            self._bm25 = bm25
        return len(entries)

    def search(
        self,
        query: str,
        k: int = 20,
        file_name: str | None = None,
        user_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Search the BM25 index and return top-k matching chunks with positive scores."""
        if k <= 0:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        with self._lock:
            if self._bm25 is None or not self._chunks:
                return []
            scores = self._bm25.get_scores(query_tokens)
            candidates: list[dict[str, Any]] = []
            for entry, raw_score in zip(self._chunks, scores, strict=False):
                score = float(raw_score)
                if score <= 0.0:
                    continue
                if file_name is not None and entry["file_name"] != file_name:
                    continue
                if user_id is not None and entry.get("user_id") != user_id:
                    continue
                candidates.append(
                    {
                        "chunk_id": entry["chunk_id"],
                        "file_name": entry["file_name"],
                        "page_number": entry["page_number"],
                        "text": entry["text"],
                        "bm25_score": score,
                        "user_id": entry.get("user_id"),
                    }
                )

        candidates.sort(key=lambda item: float(item["bm25_score"]), reverse=True)
        return candidates[:k]


_GLOBAL_INDEX = KeywordIndex()


def get_keyword_index() -> KeywordIndex:
    """Return the process-wide BM25 KeywordIndex instance."""
    return _GLOBAL_INDEX


def rebuild_keyword_index(database_url: str | None = None) -> int:
    """Rebuild the global BM25 index from all chunks stored in SQLite."""
    with get_session(database_url) as session:
        rows = session.execute(
            select(
                Chunk.chunk_id,
                Document.file_name,
                Document.user_id,
                Page.page_number,
                Chunk.text,
            )
            .join(Document, Document.doc_id == Chunk.doc_id)
            .join(Page, Page.page_id == Chunk.page_id)
        ).all()

    chunks = [
        {
            "chunk_id": row.chunk_id,
            "file_name": row.file_name,
            "page_number": int(row.page_number),
            "text": row.text,
            "user_id": row.user_id,
        }
        for row in rows
    ]
    return _GLOBAL_INDEX.rebuild(chunks)
