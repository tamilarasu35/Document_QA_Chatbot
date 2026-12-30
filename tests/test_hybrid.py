"""Tests for Phase 11 BM25 keyword index, Tamil tokenization, RRF fusion, and reranking."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from app.answer import ask
from app.keyword_index import KeywordIndex, tokenize
from app.retrieve import reciprocal_rank_fusion, retrieve
from app.vector_store import add_chunks


def test_rrf_arithmetic_exact_scores() -> None:
    """RRF computes exact sum(1 / (60 + rank)) using 1-based ranks."""
    vec_hits = [{"chunk_id": "A"}, {"chunk_id": "B"}, {"chunk_id": "C"}]
    bm25_hits = [{"chunk_id": "B"}, {"chunk_id": "D"}, {"chunk_id": "A"}]

    scores = reciprocal_rank_fusion([vec_hits, bm25_hits], k=60)
    assert scores["A"] == pytest.approx(1.0 / 61 + 1.0 / 63)
    assert scores["B"] == pytest.approx(1.0 / 62 + 1.0 / 61)
    assert scores["C"] == pytest.approx(1.0 / 63)
    assert scores["D"] == pytest.approx(1.0 / 62)


def test_tamil_tokenization_preserves_combining_vowel_signs() -> None:
    """Tamil words with vowel signs/pulli (e.g., சென்னை) remain single tokens."""
    tokens = tokenize("வணக்கம், சென்னை நகரம்! INV-4471.")
    assert "சென்னை" in tokens
    assert "வணக்கம்" in tokens
    assert "நகரம்" in tokens
    assert "inv" in tokens
    assert "4471" in tokens


def test_hybrid_ranks_exact_code_first_despite_low_vector_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Query 'INV-4471' ranks the matching chunk first even when fake vectors rank it last."""
    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    chroma_dir = tmp_path / "chroma"
    monkeypatch.setenv("CHROMA_DIR", str(chroma_dir))
    monkeypatch.setenv("CHROMA_COLLECTION", "docs")
    monkeypatch.setenv("RERANK_ENABLED", "false")
    monkeypatch.setenv("CANDIDATE_K", "20")

    chunks = [
        {
            "chunk_id": "general.pdf_p1_c0",
            "file_name": "general.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "text": "Annual leave policy explains vacation carryover rules.",
        },
        {
            "chunk_id": "other.pdf_p1_c0",
            "file_name": "other.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "text": "Travel guidelines cover train and hotel bookings.",
        },
        {
            "chunk_id": "invoices.pdf_p3_c0",
            "file_name": "invoices.pdf",
            "page_number": 3,
            "chunk_index": 0,
            "text": "Payment receipt for invoice INV-4471 was cleared on May 12.",
        },
    ]

    # Force fake vectors to rank general.pdf highest and invoices.pdf lowest (orthogonal).
    def _skewed_embed(texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            if "INV-4471" in t and "receipt" in t:
                out.append([0.0, 1.0, 0.0])  # orthogonal to query
            elif "Travel" in t:
                out.append([0.5, 0.5, 0.0])
            else:
                out.append([1.0, 0.0, 0.0])  # matches query vector closely!
        return out

    add_chunks(chunks, _skewed_embed([c["text"] for c in chunks]))
    kw_index = KeywordIndex(chunks)

    # Sanity check: vector-only puts general.pdf first, NOT invoices.pdf.
    vec_only = retrieve("INV-4471", k=3, mode="vector", embed_fn=_skewed_embed)
    assert vec_only[0]["chunk_id"] == "general.pdf_p1_c0"

    # Hybrid puts INV-4471 chunk FIRST via BM25 + RRF tie-break/boost!
    # Wait: general.pdf is rank 1 in vector (1/61) and absent in BM25 (0);
    # invoices.pdf is rank 3 in vector (1/63) and rank 1 in BM25 (1/61) -> 1/61 + 1/63 > 1/61!
    hybrid_hits = retrieve(
        "INV-4471",
        k=3,
        mode="hybrid",
        embed_fn=_skewed_embed,
        keyword_index=kw_index,
    )
    assert hybrid_hits[0]["chunk_id"] == "invoices.pdf_p3_c0"
    assert hybrid_hits[0]["bm25_score"] > 0.0
    assert hybrid_hits[0]["rrf_score"] == pytest.approx(1.0 / 61 + 1.0 / 63)
    assert "vector_score" in hybrid_hits[0]
    assert "rerank_score" in hybrid_hits[0]
    assert "score" in hybrid_hits[0]


def test_keyword_index_user_id_filter() -> None:
    """KeywordIndex filters search results by user_id when provided."""
    kw = KeywordIndex(
        [
            {
                "chunk_id": "u1_c0",
                "file_name": "a.pdf",
                "page_number": 1,
                "text": "Project Phoenix launch code INV-9001.",
                "user_id": "user-1",
            },
            {
                "chunk_id": "u2_c0",
                "file_name": "b.pdf",
                "page_number": 1,
                "text": "Project Phoenix launch code INV-9001.",
                "user_id": "user-2",
            },
        ]
    )
    hits_u1 = kw.search("INV-9001", k=5, user_id="user-1")
    assert [h["chunk_id"] for h in hits_u1] == ["u1_c0"]


def test_reranker_mocked_orders_by_rerank_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When RERANK_ENABLED=true, final hit order and hit['score'] follow rerank scores."""
    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    chroma_dir = tmp_path / "chroma"
    monkeypatch.setenv("CHROMA_DIR", str(chroma_dir))
    monkeypatch.setenv("CHROMA_COLLECTION", "docs")
    monkeypatch.setenv("RERANK_ENABLED", "true")

    chunks = [
        {
            "chunk_id": "c1",
            "file_name": "a.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "text": "First candidate text.",
        },
        {
            "chunk_id": "c2",
            "file_name": "b.pdf",
            "page_number": 2,
            "chunk_index": 0,
            "text": "Second candidate text.",
        },
        {
            "chunk_id": "c3",
            "file_name": "c.pdf",
            "page_number": 3,
            "chunk_index": 0,
            "text": "Third candidate text.",
        },
    ]

    def _embed(texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    add_chunks(chunks, _embed([c["text"] for c in chunks]))
    kw_index = KeywordIndex(chunks)

    class _FakeReranker:
        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            score_map = {
                "First candidate text.": -0.5,
                "Second candidate text.": 2.4,
                "Third candidate text.": 0.9,
            }
            return [score_map[doc_text] for _q, doc_text in pairs]

    hits = retrieve(
        "candidate",
        k=2,
        mode="hybrid",
        embed_fn=_embed,
        keyword_index=kw_index,
        reranker=_FakeReranker(),
    )
    assert [h["chunk_id"] for h in hits] == ["c2", "c3"]
    assert hits[0]["rerank_score"] == pytest.approx(2.4)
    assert hits[0]["score"] == pytest.approx(2.4)
    assert hits[1]["rerank_score"] == pytest.approx(0.9)
    assert hits[1]["score"] == pytest.approx(0.9)


def test_rerank_scores_below_threshold_refuses_without_calling_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When RERANK_ENABLED=true and all rerank scores < RERANK_THRESHOLD, refuse without LLM."""
    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    monkeypatch.setenv("RERANK_ENABLED", "true")
    monkeypatch.setenv("RERANK_THRESHOLD", "0.25")
    monkeypatch.setenv("SCORE_THRESHOLD", "0.0")  # lower score threshold must NOT override

    called = False

    class _FakeMessages:
        def create(self, **kwargs):
            nonlocal called
            called = True
            return SimpleNamespace(
                content=[SimpleNamespace(text="Should not run [S1].")],
                usage=SimpleNamespace(input_tokens=10, output_tokens=5),
            )

    hits = [
        {
            "chunk_id": "c1",
            "file_name": "a.pdf",
            "page_number": 1,
            "text": "Weak match",
            "vector_score": 0.9,
            "bm25_score": 1.2,
            "rerank_score": 0.1,
            "score": 0.1,
        },
        {
            "chunk_id": "c2",
            "file_name": "b.pdf",
            "page_number": 2,
            "text": "Very weak match",
            "vector_score": 0.8,
            "bm25_score": 0.5,
            "rerank_score": -1.4,
            "score": -1.4,
        },
    ]

    result = ask(
        "Unrelated query?",
        retrieve_fn=lambda *_args, **_kwargs: hits,
        client=SimpleNamespace(messages=_FakeMessages()),
    )
    assert result["refused"] is True
    assert result["answer"] == "I don't know"
    assert result["citations"] == []
    assert result["best_score"] == pytest.approx(0.1)
    assert called is False
