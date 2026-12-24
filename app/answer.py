"""Grounded prompt building, LLM call, and citation parsing."""

from collections.abc import Callable
from pathlib import Path
import re
import time
from typing import Any

from anthropic import Anthropic

from app.config import get_settings
from app.retrieve import retrieve

SYSTEM_PROMPT = (
    "Answer ONLY from the numbered sources. Cite every claim as [S1], [S2]. "
    "If the sources do not contain the answer, reply exactly: I don't know."
)

_CITATION_PATTERN = re.compile(r"\[S(\d+)\]")


def build_context(hits: list[dict[str, Any]]) -> str:
    """Format retrieved chunks into numbered source blocks for the LLM prompt."""
    return "\n\n".join(
        f"[S{index + 1}] {hit['file_name']}, page {hit['page_number']}\n{hit['text']}"
        for index, hit in enumerate(hits)
    )


def _strip_invalid_citations(text: str, source_count: int) -> str:
    """Remove any [S#] markers whose 1-based index is outside 1..source_count."""

    def _replace(match: re.Match[str]) -> str:
        idx = int(match.group(1))
        return match.group(0) if 1 <= idx <= source_count else ""

    cleaned = _CITATION_PATTERN.sub(_replace, text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r" +([.,;:!?])", r"\1", cleaned)
    return cleaned.strip()


def _extract_response_text(message: Any) -> str:
    """Extract concatenated text from an Anthropic message response."""
    blocks = getattr(message, "content", []) or []
    parts: list[str] = []
    for block in blocks:
        text = getattr(block, "text", None)
        if isinstance(text, str):
            parts.append(text)
    return "".join(parts).strip()


def _compute_cost_usd(
    input_tokens: int,
    output_tokens: int,
    price_input_per_mtok: float,
    price_output_per_mtok: float,
) -> float:
    """Compute LLM API cost in USD from token counts and per-million-token prices."""
    return (
        input_tokens * price_input_per_mtok + output_tokens * price_output_per_mtok
    ) / 1_000_000.0


def ask(
    question: str,
    file_name: str | None = None,
    *,
    k: int | None = None,
    score_threshold: float | None = None,
    model_name: str | None = None,
    retrieve_fn: Callable[..., list[dict[str, Any]]] | None = None,
    client: Any | None = None,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    persist_dir: str | Path | None = None,
    collection_name: str | None = None,
) -> dict[str, Any]:
    """Retrieve sources, enforce threshold/citation guards, and return a cited answer."""
    start_time = time.perf_counter()
    settings = get_settings()
    resolved_k = settings.top_k if k is None else k
    resolved_threshold = (
        settings.score_threshold if score_threshold is None else score_threshold
    )

    if retrieve_fn is not None:
        hits = retrieve_fn(question, k=resolved_k, file_name=file_name)
    else:
        extra_kwargs: dict[str, Any] = {}
        if embed_fn is not None:
            extra_kwargs["embed_fn"] = embed_fn
        if persist_dir is not None:
            extra_kwargs["persist_dir"] = persist_dir
        if collection_name is not None:
            extra_kwargs["collection_name"] = collection_name
        hits = retrieve(question, k=resolved_k, file_name=file_name, **extra_kwargs)

    best_score = max((float(hit["score"]) for hit in hits), default=0.0)
    if not hits or best_score < resolved_threshold:
        latency_ms = int((time.perf_counter() - start_time) * 1000)
        return {
            "answer": "I don't know",
            "refused": True,
            "citations": [],
            "sources": hits,
            "best_score": best_score,
            "latency_ms": latency_ms,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
        }

    if client is None and not settings.anthropic_api_key:
        raise ValueError("ANTHROPIC_API_KEY must be set before calling Claude.")

    anthropic_client = (
        client if client is not None else Anthropic(api_key=settings.anthropic_api_key)
    )
    context = build_context(hits)
    resolved_model = settings.model_name if model_name is None else model_name
    message = anthropic_client.messages.create(
        model=resolved_model,
        max_tokens=settings.max_tokens,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"Sources:\n{context}\n\nQuestion: {question}",
            }
        ],
    )

    raw_answer = _extract_response_text(message)
    usage = getattr(message, "usage", None)
    input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
    cost_usd = _compute_cost_usd(
        input_tokens,
        output_tokens,
        settings.price_input_per_mtok,
        settings.price_output_per_mtok,
    )

    if raw_answer.strip() == "I don't know":
        latency_ms = int((time.perf_counter() - start_time) * 1000)
        return {
            "answer": "I don't know",
            "refused": True,
            "citations": [],
            "sources": hits,
            "best_score": best_score,
            "latency_ms": latency_ms,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": cost_usd,
        }

    cited_indices = sorted(
        {
            int(num)
            for num in _CITATION_PATTERN.findall(raw_answer)
            if 1 <= int(num) <= len(hits)
        }
    )
    cleaned_answer = _strip_invalid_citations(raw_answer, len(hits))
    citations = [hits[idx - 1] for idx in cited_indices]

    if not citations:
        latency_ms = int((time.perf_counter() - start_time) * 1000)
        return {
            "answer": "I don't know",
            "refused": True,
            "citations": [],
            "sources": hits,
            "best_score": best_score,
            "latency_ms": latency_ms,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": cost_usd,
        }

    latency_ms = int((time.perf_counter() - start_time) * 1000)
    return {
        "answer": cleaned_answer,
        "refused": False,
        "citations": citations,
        "sources": hits,
        "best_score": best_score,
        "latency_ms": latency_ms,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": cost_usd,
    }
