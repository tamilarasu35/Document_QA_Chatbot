"""Grounded prompt building, LLM call, and citation parsing."""

import json
import re
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
from anthropic import Anthropic

from app.config import get_settings
from app.db import Document, get_session
from app.intent import classify_intent, detect_language
from app.retrieve import retrieve
from app.summarize import summarize_documents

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


def _resolve_llm_provider(model_name: str, configured_provider: str) -> str:
    """Resolve whether to route generation to Gemini or Anthropic."""
    lowered_model = model_name.strip().lower()
    if lowered_model.startswith("gemini"):
        return "gemini"
    if lowered_model.startswith("claude") and configured_provider.strip().lower() != "gemini":
        return "anthropic"
    return configured_provider.strip().lower() or "anthropic"


def _call_gemini_generate(
    *,
    model_name: str,
    max_tokens: int,
    system_prompt: str,
    user_prompt: str,
    api_key: str,
    base_url: str,
    client: Any | None = None,
) -> tuple[str, int, int]:
    """Call Gemini generateContent REST API and return (text, input_tokens, output_tokens)."""
    normalized_model = model_name.removeprefix("models/")
    url = f"{base_url.rstrip('/')}/models/{normalized_model}:generateContent"
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"maxOutputTokens": max_tokens},
    }
    headers = {"x-goog-api-key": api_key}
    if client is not None:
        response = client.post(url, headers=headers, json=payload)
    else:
        response = None
        max_attempts = 5
        for attempt in range(max_attempts):
            with httpx.Client(timeout=60.0) as http_client:
                response = http_client.post(url, headers=headers, json=payload)
            if response.status_code not in (429, 500, 502, 503, 504) or attempt == max_attempts - 1:
                break
            retry_after = response.headers.get("Retry-After")
            if retry_after and retry_after.isdigit():
                delay = min(60.0, float(retry_after))
            elif response.status_code == 429:
                delay = float(min(30, 8 * (attempt + 1)))
            else:
                delay = float(2**attempt)
            time.sleep(delay)
    assert response is not None
    response.raise_for_status()
    data = response.json()

    candidates = data.get("candidates") or []
    parts: list[str] = []
    if candidates:
        content = candidates[0].get("content") or {}
        for part in content.get("parts") or []:
            text = part.get("text")
            if isinstance(text, str):
                parts.append(text)

    usage = data.get("usageMetadata") or {}
    input_tokens = int(usage.get("promptTokenCount", 0) or 0)
    output_tokens = int(usage.get("candidatesTokenCount", 0) or 0)
    return "".join(parts).strip(), input_tokens, output_tokens


def _resolve_doc_ids_for_summary(
    user_id: str | None,
    file_name: str | None,
    database_url: str | None = None,
) -> list[str]:
    """Return document IDs belonging to user_id (optionally filtered by file_name)."""
    from sqlalchemy import select

    with get_session(database_url) as session:
        stmt = select(Document.doc_id).where(Document.status != "failed")
        if user_id is not None:
            stmt = stmt.where(Document.user_id == user_id)
        else:
            stmt = stmt.where(Document.user_id.is_(None))
        if file_name:
            stmt = stmt.where(Document.file_name == file_name)
        return list(session.scalars(stmt.order_by(Document.file_name.asc())).all())


def ask(
    question: str,
    file_name: str | None = None,
    *,
    k: int | None = None,
    score_threshold: float | None = None,
    mode: str | None = None,
    user_id: str | None = None,
    model_name: str | None = None,
    retrieve_fn: Callable[..., list[dict[str, Any]]] | None = None,
    client: Any | None = None,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    persist_dir: str | Path | None = None,
    collection_name: str | None = None,
    database_url: str | None = None,
    doc_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Route by intent: summarize whole docs or retrieve sources and return a cited answer."""
    intent = classify_intent(question)
    if intent == "summarize":
        target_doc_ids = (
            doc_ids
            if doc_ids is not None
            else _resolve_doc_ids_for_summary(
                user_id=user_id,
                file_name=file_name,
                database_url=database_url,
            )
        )
        return summarize_documents(
            target_doc_ids,
            user_id=user_id,
            language=detect_language(question),
            client=client,
            model_name=model_name,
            database_url=database_url,
        )

    start_time = time.perf_counter()
    settings = get_settings()
    resolved_k = settings.top_k if k is None else k
    if score_threshold is not None:
        resolved_threshold = score_threshold
    elif settings.rerank_enabled:
        resolved_threshold = settings.rerank_threshold
    else:
        resolved_threshold = settings.score_threshold

    if retrieve_fn is not None:
        hits = retrieve_fn(question, k=resolved_k, file_name=file_name)
    else:
        extra_kwargs: dict[str, Any] = {}
        if mode is not None:
            extra_kwargs["mode"] = mode
        if user_id is not None:
            extra_kwargs["user_id"] = user_id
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
            "refusal_reason": "no_hits" if not hits else "below_threshold",
            "citations": [],
            "sources": hits,
            "best_score": best_score,
            "latency_ms": latency_ms,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
            "route_used": "qa",
            "intent": "qa",
            "cached": False,
            "batches_used": 0,
        }

    context = build_context(hits)
    resolved_model = settings.model_name if model_name is None else model_name
    user_prompt = f"Sources:\n{context}\n\nQuestion: {question}"

    if client is not None and hasattr(client, "messages"):
        provider = "anthropic"
    elif client is not None and hasattr(client, "post"):
        provider = "gemini"
    else:
        provider = _resolve_llm_provider(resolved_model, settings.llm_provider)

    if provider == "gemini":
        if client is None and not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY must be set before calling Gemini.")
        gemini_model = (
            settings.gemini_model_name
            if resolved_model.lower().startswith("claude")
            else resolved_model
        )
        raw_answer, input_tokens, output_tokens = _call_gemini_generate(
            model_name=gemini_model,
            max_tokens=settings.max_tokens,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            api_key=settings.gemini_api_key,
            base_url=settings.gemini_base_url,
            client=client,
        )
    else:
        if client is None and not settings.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY must be set before calling Claude.")
        anthropic_client = (
            client if client is not None else Anthropic(api_key=settings.anthropic_api_key)
        )
        message = anthropic_client.messages.create(
            model=resolved_model,
            max_tokens=settings.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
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
            "refusal_reason": "model_refused",
            "citations": [],
            "sources": hits,
            "best_score": best_score,
            "latency_ms": latency_ms,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": cost_usd,
            "route_used": "qa",
            "intent": "qa",
            "cached": False,
            "batches_used": 0,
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
            "refusal_reason": "no_valid_citations",
            "citations": [],
            "sources": hits,
            "best_score": best_score,
            "latency_ms": latency_ms,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": cost_usd,
            "route_used": "qa",
            "intent": "qa",
            "cached": False,
            "batches_used": 0,
        }

    latency_ms = int((time.perf_counter() - start_time) * 1000)
    return {
        "answer": cleaned_answer,
        "refused": False,
        "refusal_reason": None,
        "citations": citations,
        "sources": hits,
        "best_score": best_score,
        "latency_ms": latency_ms,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": cost_usd,
        "route_used": "qa",
        "intent": "qa",
        "cached": False,
        "batches_used": 0,
    }


def _stream_gemini_generate(
    *,
    model_name: str,
    max_tokens: int,
    system_prompt: str,
    user_prompt: str,
    api_key: str,
    base_url: str,
    client: Any | None = None,
) -> Iterator[tuple[str, Any]]:
    """Stream text deltas from Gemini streamGenerateContent SSE endpoint."""
    normalized_model = model_name.removeprefix("models/")
    url = f"{base_url.rstrip('/')}/models/{normalized_model}:streamGenerateContent"
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"maxOutputTokens": max_tokens},
    }
    headers = {"x-goog-api-key": api_key}
    params = {"alt": "sse"}
    input_tokens = 0
    output_tokens = 0

    def _consume(http_client: httpx.Client) -> Iterator[tuple[str, Any]]:
        nonlocal input_tokens, output_tokens
        with http_client.stream("POST", url, params=params, headers=headers, json=payload) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line or not line.startswith("data:"):
                    continue
                raw_json = line[5:].strip()
                if not raw_json or raw_json == "[DONE]":
                    continue
                data = json.loads(raw_json)
                usage = data.get("usageMetadata") or {}
                if usage:
                    input_tokens = int(usage.get("promptTokenCount", input_tokens) or 0)
                    output_tokens = int(usage.get("candidatesTokenCount", output_tokens) or 0)
                candidates = data.get("candidates") or []
                if candidates:
                    content = candidates[0].get("content") or {}
                    for part in content.get("parts") or []:
                        text = part.get("text")
                        if isinstance(text, str) and text:
                            yield ("token", text)

    if client is not None:
        yield from _consume(client)
    else:
        with httpx.Client(timeout=60.0) as managed_client:
            yield from _consume(managed_client)

    yield ("usage", (input_tokens, output_tokens))


def stream_ask(
    question: str,
    file_name: str | None = None,
    *,
    k: int | None = None,
    score_threshold: float | None = None,
    mode: str | None = None,
    user_id: str | None = None,
    model_name: str | None = None,
    retrieve_fn: Callable[..., list[dict[str, Any]]] | None = None,
    client: Any | None = None,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    persist_dir: str | Path | None = None,
    collection_name: str | None = None,
    database_url: str | None = None,
    doc_ids: list[str] | None = None,
) -> Iterator[tuple[str, Any]]:
    """Stream RAG or whole-document summary yielding ('sources', hits), ('token', delta)..., ('done', result)."""
    if classify_intent(question) == "summarize":
        target_doc_ids = (
            doc_ids
            if doc_ids is not None
            else _resolve_doc_ids_for_summary(
                user_id=user_id,
                file_name=file_name,
                database_url=database_url,
            )
        )
        summary_result = summarize_documents(
            target_doc_ids,
            user_id=user_id,
            language=detect_language(question),
            client=client,
            model_name=model_name,
            database_url=database_url,
        )
        yield ("sources", summary_result["sources"])
        if not summary_result["refused"] and summary_result["summary"]:
            text = str(summary_result["summary"])
            for line in text.splitlines(keepends=True):
                if line:
                    yield ("token", line)
        yield ("done", summary_result)
        return

    start_time = time.perf_counter()
    settings = get_settings()
    resolved_k = settings.top_k if k is None else k
    if score_threshold is not None:
        resolved_threshold = score_threshold
    elif settings.rerank_enabled:
        resolved_threshold = settings.rerank_threshold
    else:
        resolved_threshold = settings.score_threshold

    if retrieve_fn is not None:
        hits = retrieve_fn(question, k=resolved_k, file_name=file_name)
    else:
        extra_kwargs: dict[str, Any] = {}
        if mode is not None:
            extra_kwargs["mode"] = mode
        if user_id is not None:
            extra_kwargs["user_id"] = user_id
        if embed_fn is not None:
            extra_kwargs["embed_fn"] = embed_fn
        if persist_dir is not None:
            extra_kwargs["persist_dir"] = persist_dir
        if collection_name is not None:
            extra_kwargs["collection_name"] = collection_name
        hits = retrieve(question, k=resolved_k, file_name=file_name, **extra_kwargs)

    yield ("sources", hits)

    best_score = max((float(hit["score"]) for hit in hits), default=0.0)
    if not hits or best_score < resolved_threshold:
        latency_ms = int((time.perf_counter() - start_time) * 1000)
        yield (
            "done",
            {
                "answer": "I don't know",
                "refused": True,
                "refusal_reason": "no_hits" if not hits else "below_threshold",
                "citations": [],
                "sources": hits,
                "best_score": best_score,
                "latency_ms": latency_ms,
                "input_tokens": 0,
                "output_tokens": 0,
                "cost_usd": 0.0,
                "route_used": "qa",
                "intent": "qa",
                "cached": False,
                "batches_used": 0,
            },
        )
        return

    context = build_context(hits)
    resolved_model = settings.model_name if model_name is None else model_name
    user_prompt = f"Sources:\n{context}\n\nQuestion: {question}"

    if client is not None and hasattr(client, "messages"):
        provider = "anthropic"
    elif client is not None and hasattr(client, "stream"):
        provider = "gemini"
    else:
        provider = _resolve_llm_provider(resolved_model, settings.llm_provider)

    deltas: list[str] = []
    input_tokens = 0
    output_tokens = 0

    if provider == "gemini":
        if client is None and not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY must be set before calling Gemini.")
        gemini_model = (
            settings.gemini_model_name
            if resolved_model.lower().startswith("claude")
            else resolved_model
        )
        for event_type, value in _stream_gemini_generate(
            model_name=gemini_model,
            max_tokens=settings.max_tokens,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            api_key=settings.gemini_api_key,
            base_url=settings.gemini_base_url,
            client=client,
        ):
            if event_type == "token":
                deltas.append(value)
                yield ("token", value)
            elif event_type == "usage":
                input_tokens, output_tokens = value
    else:
        if client is None and not settings.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY must be set before calling Claude.")
        anthropic_client = (
            client if client is not None else Anthropic(api_key=settings.anthropic_api_key)
        )
        with anthropic_client.messages.stream(
            model=resolved_model,
            max_tokens=settings.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        ) as stream:
            for delta in stream.text_stream:
                if delta:
                    deltas.append(delta)
                    yield ("token", delta)
            if hasattr(stream, "get_final_message"):
                final_msg = stream.get_final_message()
                usage = getattr(final_msg, "usage", None)
                input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
                output_tokens = int(getattr(usage, "output_tokens", 0) or 0)

    raw_answer = "".join(deltas)
    cost_usd = _compute_cost_usd(
        input_tokens,
        output_tokens,
        settings.price_input_per_mtok,
        settings.price_output_per_mtok,
    )

    if raw_answer.strip() == "I don't know":
        latency_ms = int((time.perf_counter() - start_time) * 1000)
        yield (
            "done",
            {
                "answer": "I don't know",
                "refused": True,
                "refusal_reason": "model_refused",
                "citations": [],
                "sources": hits,
                "best_score": best_score,
                "latency_ms": latency_ms,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost_usd": cost_usd,
                "route_used": "qa",
                "intent": "qa",
                "cached": False,
                "batches_used": 0,
            },
        )
        return

    cited_indices = sorted(
        {
            int(num)
            for num in _CITATION_PATTERN.findall(raw_answer)
            if 1 <= int(num) <= len(hits)
        }
    )
    cleaned_answer = _strip_invalid_citations(raw_answer, len(hits))
    citations = [hits[idx - 1] for idx in cited_indices]

    latency_ms = int((time.perf_counter() - start_time) * 1000)
    if not citations:
        yield (
            "done",
            {
                "answer": "I don't know",
                "refused": True,
                "refusal_reason": "no_valid_citations",
                "citations": [],
                "sources": hits,
                "best_score": best_score,
                "latency_ms": latency_ms,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost_usd": cost_usd,
                "route_used": "qa",
                "intent": "qa",
                "cached": False,
                "batches_used": 0,
            },
        )
        return

    yield (
        "done",
        {
            "answer": cleaned_answer,
            "refused": False,
            "refusal_reason": None,
            "citations": citations,
            "sources": hits,
            "best_score": best_score,
            "latency_ms": latency_ms,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": cost_usd,
            "route_used": "qa",
            "intent": "qa",
            "cached": False,
            "batches_used": 0,
        },
    )
