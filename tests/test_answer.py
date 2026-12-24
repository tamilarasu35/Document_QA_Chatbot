"""Tests for Phase 3 retrieval, threshold refusal, citation parsing, and cost/latency."""

from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from app.answer import SYSTEM_PROMPT, ask, build_context
from app.retrieve import retrieve
from app.vector_store import add_chunks


def _make_fake_claude(reply_text: str, input_tokens: int = 1000, output_tokens: int = 200):
    """Build a mock Anthropic client and record calls without network access."""
    calls: list[dict] = []

    class _FakeMessages:
        def create(self, **kwargs) -> SimpleNamespace:
            calls.append(kwargs)
            return SimpleNamespace(
                content=[SimpleNamespace(text=reply_text)],
                usage=SimpleNamespace(
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                ),
            )

    client = SimpleNamespace(messages=_FakeMessages())
    return client, calls


def _sample_hits(scores: list[float] | None = None) -> list[dict]:
    """Create sample retrieval hits for mocked answer tests."""
    chosen_scores = [0.85, 0.72, 0.61] if scores is None else scores
    return [
        {
            "chunk_id": f"doc.pdf_p{i + 1}_c0",
            "text": f"Evidence text on page {i + 1}.",
            "file_name": "doc.pdf",
            "page_number": i + 1,
            "score": score,
        }
        for i, score in enumerate(chosen_scores)
    ]


def test_build_context_formats_numbered_sources() -> None:
    """build_context numbers sources [S1], [S2] with file_name and page_number."""
    hits = _sample_hits([0.9, 0.8])
    context = build_context(hits)
    assert "[S1] doc.pdf, page 1\nEvidence text on page 1." in context
    assert "[S2] doc.pdf, page 2\nEvidence text on page 2." in context


def test_retrieve_returns_similarity_score_one_minus_distance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """retrieve embeds the question with the same embed_fn and computes score = 1 - distance."""
    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    chroma_dir = tmp_path / "chroma"
    monkeypatch.setenv("CHROMA_DIR", str(chroma_dir))
    monkeypatch.setenv("CHROMA_COLLECTION", "docs")

    def _fake_embed(texts: list[str]) -> list[list[float]]:
        return [
            [1.0, 0.0] if "leave" in t.lower() else [0.0, 1.0]
            for t in texts
        ]

    chunks = [
        {
            "chunk_id": "leave.pdf_p2_c0",
            "file_name": "leave.pdf",
            "page_number": 2,
            "chunk_index": 0,
            "text": "Annual leave is 20 days.",
        },
        {
            "chunk_id": "other.pdf_p1_c0",
            "file_name": "other.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "text": "Office Wi-Fi instructions.",
        },
    ]
    add_chunks(chunks, _fake_embed([c["text"] for c in chunks]))

    hits = retrieve("How many annual leave days?", k=2, embed_fn=_fake_embed)
    assert len(hits) == 2
    assert hits[0]["file_name"] == "leave.pdf"
    assert hits[0]["page_number"] == 2
    assert hits[0]["score"] == pytest.approx(1.0, abs=1e-5)
    assert hits[1]["score"] == pytest.approx(0.0, abs=1e-5)


def test_score_below_threshold_refuses_without_calling_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When best retrieval score is below SCORE_THRESHOLD, refuse without invoking Claude."""
    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    monkeypatch.setenv("SCORE_THRESHOLD", "0.35")

    hits = _sample_hits([0.29, 0.15])
    client, calls = _make_fake_claude("Should never be called [S1].")

    result = ask(
        "What is the CEO's favorite color?",
        retrieve_fn=lambda q, k, file_name=None: hits,
        client=client,
    )

    assert result["refused"] is True
    assert result["answer"] == "I don't know"
    assert result["citations"] == []
    assert result["sources"] == hits
    assert result["best_score"] == pytest.approx(0.29)
    assert calls == []


def test_valid_cited_answer_maps_citations_to_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid [S#] citations map back to the exact cited source dicts."""
    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    monkeypatch.setenv("MODEL_NAME", "claude-test-model")
    hits = _sample_hits([0.88, 0.77, 0.66])
    client, calls = _make_fake_claude("Employees get 20 days [S1] with approval [S3].")

    result = ask(
        "How does leave work?",
        retrieve_fn=lambda q, k, file_name=None: hits,
        client=client,
    )

    assert result["refused"] is False
    assert result["answer"] == "Employees get 20 days [S1] with approval [S3]."
    assert result["citations"] == [hits[0], hits[2]]
    assert result["sources"] == hits
    assert calls[0]["system"] == SYSTEM_PROMPT
    assert calls[0]["model"] == "claude-test-model"
    assert calls[0]["max_tokens"] == 800


def test_model_returns_i_dont_know_sets_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If Claude replies 'I don't know', refused=True and citations=[]."""
    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    hits = _sample_hits([0.80, 0.65])
    client, _ = _make_fake_claude("  I don't know  ")

    result = ask(
        "Unanswerable detail?",
        retrieve_fn=lambda q, k, file_name=None: hits,
        client=client,
    )

    assert result["refused"] is True
    assert result["answer"] == "I don't know"
    assert result["citations"] == []


def test_invalid_citation_marker_is_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Out-of-range markers like [S9] are dropped; if none remain, answer is refused."""
    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    hits = _sample_hits([0.85, 0.70, 0.60])

    # Case 1: valid [S1] alongside invalid [S9] -> [S9] dropped, [S1] kept
    client_mixed, _ = _make_fake_claude("Policy allows remote work [S1] [S9].")
    mixed_res = ask(
        "Can we work remotely?",
        retrieve_fn=lambda q, k, file_name=None: hits,
        client=client_mixed,
    )
    assert mixed_res["refused"] is False
    assert "[S9]" not in mixed_res["answer"]
    assert "[S1]" in mixed_res["answer"]
    assert mixed_res["citations"] == [hits[0]]

    # Case 2: only invalid [S9] -> dropped, no valid citations remain -> refused=True
    client_only_invalid, _ = _make_fake_claude("Policy allows remote work [S9].")
    invalid_only_res = ask(
        "Can we work remotely?",
        retrieve_fn=lambda q, k, file_name=None: hits,
        client=client_only_invalid,
    )
    assert invalid_only_res["refused"] is True
    assert invalid_only_res["citations"] == []
    assert invalid_only_res["answer"] == "I don't know"


def test_cost_and_latency_fields_populated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cost and latency fields are calculated from token counts and configured pricing."""
    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    monkeypatch.setenv("PRICE_INPUT_PER_MTOK", "3.0")
    monkeypatch.setenv("PRICE_OUTPUT_PER_MTOK", "15.0")

    hits = _sample_hits([0.90])
    client, _ = _make_fake_claude(
        "Answer from source [S1].",
        input_tokens=1_000_000,
        output_tokens=100_000,
    )

    result = ask(
        "How much does this cost?",
        retrieve_fn=lambda q, k, file_name=None: hits,
        client=client,
    )

    assert result["input_tokens"] == 1_000_000
    assert result["output_tokens"] == 100_000
    assert result["cost_usd"] == pytest.approx(4.5)
    assert isinstance(result["latency_ms"], int)
    assert result["latency_ms"] >= 0


def test_gemini_provider_generates_cited_answer_with_mock_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ask() supports Gemini generateContent REST responses and parses citations/tokens."""
    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("MODEL_NAME", "gemini-2.5-flash")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    hits = _sample_hits([0.91, 0.72])

    def _handler(request: httpx.Request) -> httpx.Response:
        assert "gemini-2.5-flash:generateContent" in str(request.url)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": "Employees get 20 days of leave [S1]."}]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 300,
                    "candidatesTokenCount": 25,
                },
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_handler)) as mock_http:
        result = ask(
            "How many days of leave?",
            retrieve_fn=lambda q, k, file_name=None: hits,
            client=mock_http,
        )

    assert result["refused"] is False
    assert result["citations"] == [hits[0]]
    assert result["input_tokens"] == 300
    assert result["output_tokens"] == 25
