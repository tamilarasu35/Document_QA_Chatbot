"""Whole-document direct and map-reduce summarization with SQLite caching."""

import hashlib
import json
import re
import time
from collections import defaultdict
from typing import Any

from anthropic import Anthropic
from sqlalchemy import select

from app.config import get_settings
from app.db import Chunk, Document, Page, Summary, get_session

_CITATION_PATTERN = re.compile(r"\[S(\d+)\]")

_DIRECT_SYSTEM_PROMPT = (
    "You summarize uploaded documents strictly from the provided numbered sources. "
    "Write clear sections titled exactly: Purpose, Main topics, Key points, Conclusions. "
    "Cite every claim using ONLY the provided source markers such as [S1], [S2]. "
    "Do not invent facts or citation numbers."
)

_MAP_SYSTEM_PROMPT = (
    "Summarize the provided batch of document pages faithfully and concisely. "
    "Preserve the main purpose, topics, key facts, and conclusions without inventing information."
)

_REDUCE_SYSTEM_PROMPT = (
    "Combine the numbered batch summaries into one cohesive document summary strictly from those inputs. "
    "Write clear sections titled exactly: Purpose, Main topics, Key points, Conclusions. "
    "Cite every claim using ONLY the provided source markers such as [S1], [S2]. "
    "Do not invent facts or citation numbers."
)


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


def _call_llm(
    *,
    system_prompt: str,
    user_prompt: str,
    model_name: str,
    client: Any | None = None,
) -> tuple[str, int, int]:
    """Call Anthropic or Gemini using the same provider resolution as Q&A."""
    from app.answer import (
        _call_gemini_generate,
        _extract_response_text,
        _resolve_llm_provider,
    )

    settings = get_settings()
    if client is not None and hasattr(client, "messages"):
        provider = "anthropic"
    elif client is not None and hasattr(client, "post"):
        provider = "gemini"
    else:
        provider = _resolve_llm_provider(model_name, settings.llm_provider)

    if provider == "gemini":
        if client is None and not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY must be set before calling Gemini.")
        gemini_model = (
            settings.gemini_model_name
            if model_name.lower().startswith("claude")
            else model_name
        )
        return _call_gemini_generate(
            model_name=gemini_model,
            max_tokens=settings.max_tokens,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            api_key=settings.gemini_api_key,
            base_url=settings.gemini_base_url,
            client=client,
        )

    if client is None and not settings.anthropic_api_key:
        raise ValueError("ANTHROPIC_API_KEY must be set before calling Claude.")
    anthropic_client = (
        client if client is not None else Anthropic(api_key=settings.anthropic_api_key)
    )
    message = anthropic_client.messages.create(
        model=model_name,
        max_tokens=settings.max_tokens,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )
    raw_text = _extract_response_text(message)
    usage = getattr(message, "usage", None)
    input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
    return raw_text, input_tokens, output_tokens


def _strip_invalid_citations(text: str, source_count: int) -> str:
    """Remove any [S#] citation markers outside 1..source_count."""

    def _replace(match: re.Match[str]) -> str:
        num = int(match.group(1))
        return match.group(0) if 1 <= num <= source_count else ""

    cleaned = _CITATION_PATTERN.sub(_replace, text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r" +([.,;:])", r"\1", cleaned)
    return cleaned.strip()


def _format_page_range_label(index: int, file_name: str, page_start: int, page_end: int) -> str:
    """Format a source label such as '[S1] file.pdf, pages 1-8'."""
    if page_start == page_end:
        return f"[S{index}] {file_name}, page {page_start}"
    return f"[S{index}] {file_name}, pages {page_start}-{page_end}"


def _build_content_hash(docs: list[Document], language: str) -> str:
    """Build deterministic cache key from sorted document SHA-256 values and language."""
    sha_part = "|".join(sorted(d.sha256 for d in docs))
    raw = f"{sha_part}:{language}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _language_instruction(language: str) -> str:
    """Return optional language directive for the final summary prompt."""
    if language == "ta":
        return " Write the summary content in Tamil while keeping the section headings clear."
    return ""


def _build_page_batches(
    pages_by_doc: dict[str, list[tuple[int, str]]],
    pages_per_batch: int,
) -> list[dict[str, Any]]:
    """Group consecutive pages of each document into batches of up to pages_per_batch pages."""
    batch_size = max(1, pages_per_batch)
    batches: list[dict[str, Any]] = []
    for file_name in sorted(pages_by_doc.keys()):
        page_entries = sorted(pages_by_doc[file_name], key=lambda item: item[0])
        for start in range(0, len(page_entries), batch_size):
            slice_entries = page_entries[start : start + batch_size]
            page_start = slice_entries[0][0]
            page_end = slice_entries[-1][0]
            text = "\n\n".join(
                f"Page {page_num}:\n{page_text}" for page_num, page_text in slice_entries
            )
            batches.append(
                {
                    "file_name": file_name,
                    "page_start": page_start,
                    "page_end": page_end,
                    "text": text,
                }
            )
    return batches


def summarize_documents(
    doc_ids: list[str],
    user_id: str | None = None,
    language: str = "en",
    *,
    client: Any | None = None,
    model_name: str | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Summarize one or more documents directly or via map-reduce with SQLite caching."""
    start_time = time.perf_counter()
    settings = get_settings()
    resolved_model = settings.model_name if model_name is None else model_name
    norm_lang = (language or "en").strip().lower() or "en"

    if not doc_ids:
        latency_ms = int((time.perf_counter() - start_time) * 1000)
        return {
            "summary": "No documents are available to summarize. Please upload a PDF first.",
            "answer": "No documents are available to summarize. Please upload a PDF first.",
            "refused": True,
            "refusal_reason": "empty_document",
            "citations": [],
            "sources": [],
            "steps_used": 0,
            "batches_used": 0,
            "cached": False,
            "route_used": "summarize",
            "intent": "summarize",
            "best_score": None,
            "latency_ms": latency_ms,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
        }

    with get_session(database_url) as session:
        doc_stmt = select(Document).where(Document.doc_id.in_(doc_ids))
        if user_id is not None:
            doc_stmt = doc_stmt.where(Document.user_id == user_id)
        else:
            doc_stmt = doc_stmt.where(Document.user_id.is_(None))
        docs = list(session.scalars(doc_stmt.order_by(Document.file_name.asc())).all())

        if not docs:
            latency_ms = int((time.perf_counter() - start_time) * 1000)
            msg = "No accessible documents were found to summarize."
            return {
                "summary": msg,
                "answer": msg,
                "refused": True,
                "refusal_reason": "empty_document",
                "citations": [],
                "sources": [],
                "steps_used": 0,
                "batches_used": 0,
                "cached": False,
                "route_used": "summarize",
                "intent": "summarize",
                "best_score": None,
                "latency_ms": latency_ms,
                "input_tokens": 0,
                "output_tokens": 0,
                "cost_usd": 0.0,
            }

        allowed_doc_ids = [d.doc_id for d in docs]
        primary_doc_id = allowed_doc_ids[0]
        content_hash = _build_content_hash(docs, norm_lang)

        cache_stmt = select(Summary).where(
            Summary.doc_id == primary_doc_id,
            Summary.content_hash == content_hash,
            Summary.language == norm_lang,
        )
        if user_id is not None:
            cache_stmt = cache_stmt.where(Summary.user_id == user_id)
        else:
            cache_stmt = cache_stmt.where(Summary.user_id.is_(None))
        cached_row = session.scalar(cache_stmt)
        if cached_row is not None:
            cached_citations = json.loads(cached_row.citations_json or "[]")
            latency_ms = int((time.perf_counter() - start_time) * 1000)
            return {
                "summary": cached_row.text,
                "answer": cached_row.text,
                "refused": False,
                "refusal_reason": None,
                "citations": cached_citations,
                "sources": [],
                "steps_used": 0,
                "batches_used": 0,
                "cached": True,
                "route_used": "summarize",
                "intent": "summarize",
                "best_score": None,
                "latency_ms": latency_ms,
                "input_tokens": 0,
                "output_tokens": 0,
                "cost_usd": 0.0,
            }

        chunk_rows = session.execute(
            select(
                Document.file_name,
                Page.page_number,
                Chunk.chunk_index,
                Chunk.chunk_id,
                Chunk.text,
            )
            .join(Document, Document.doc_id == Chunk.doc_id)
            .join(Page, Page.page_id == Chunk.page_id)
            .where(Chunk.doc_id.in_(allowed_doc_ids))
            .order_by(
                Document.file_name.asc(),
                Page.page_number.asc(),
                Chunk.chunk_index.asc(),
            )
        ).all()

    if not chunk_rows:
        latency_ms = int((time.perf_counter() - start_time) * 1000)
        msg = "The selected document(s) contain no extractable text to summarize."
        return {
            "summary": msg,
            "answer": msg,
            "refused": True,
            "refusal_reason": "empty_document",
            "citations": [],
            "sources": [],
            "steps_used": 0,
            "batches_used": 0,
            "cached": False,
            "route_used": "summarize",
            "intent": "summarize",
            "best_score": None,
            "latency_ms": latency_ms,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
        }

    # Group chunks into ordered per-document page texts
    page_texts_map: dict[tuple[str, int], list[str]] = defaultdict(list)
    first_chunk_id_by_page: dict[tuple[str, int], str] = {}
    total_chars = 0
    for row in chunk_rows:
        key = (str(row.file_name), int(row.page_number))
        text_val = str(row.text)
        page_texts_map[key].append(text_val)
        first_chunk_id_by_page.setdefault(key, str(row.chunk_id))
        total_chars += len(text_val)

    pages_by_doc: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for (fname, pnum), parts in sorted(page_texts_map.items()):
        pages_by_doc[fname].append((pnum, "\n".join(parts)))

    total_input_tokens = 0
    total_output_tokens = 0
    lang_note = _language_instruction(norm_lang)

    if total_chars <= settings.summary_direct_char_limit:
        # Direct single-call path
        source_ranges: list[dict[str, Any]] = []
        blocks: list[str] = []
        for idx, fname in enumerate(sorted(pages_by_doc.keys()), start=1):
            entries = sorted(pages_by_doc[fname], key=lambda item: item[0])
            p_start = entries[0][0]
            p_end = entries[-1][0]
            body_text = "\n\n".join(f"Page {pnum}:\n{ptext}" for pnum, ptext in entries)
            label = _format_page_range_label(idx, fname, p_start, p_end)
            blocks.append(f"{label}\n{body_text}")
            source_ranges.append(
                {
                    "file_name": fname,
                    "page_start": p_start,
                    "page_end": p_end,
                    "page_number": p_start,
                    "chunk_id": first_chunk_id_by_page.get((fname, p_start)),
                    "score": 1.0,
                    "text": body_text[: settings.source_excerpt_chars],
                }
            )

        user_prompt = (
            f"Sources:\n{chr(10).join(blocks)}\n\n"
            "Summarize the document(s) using sections: Purpose, Main topics, Key points, Conclusions."
            f"{lang_note}"
        )
        raw_summary, in_tok, out_tok = _call_llm(
            system_prompt=_DIRECT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            model_name=resolved_model,
            client=client,
        )
        total_input_tokens += in_tok
        total_output_tokens += out_tok
        steps_used = 1
        batches_used = 1
    else:
        # Map-reduce path
        batches = _build_page_batches(pages_by_doc, settings.summary_pages_per_batch)
        batch_summaries: list[str] = []
        source_ranges = []

        for idx, batch in enumerate(batches, start=1):
            label = _format_page_range_label(
                idx,
                batch["file_name"],
                batch["page_start"],
                batch["page_end"],
            )
            map_prompt = (
                f"{label}\n{batch['text']}\n\n"
                "Summarize this page range concisely, capturing purpose, main topics, key points, and conclusions."
            )
            batch_text, in_tok, out_tok = _call_llm(
                system_prompt=_MAP_SYSTEM_PROMPT,
                user_prompt=map_prompt,
                model_name=resolved_model,
                client=client,
            )
            total_input_tokens += in_tok
            total_output_tokens += out_tok
            batch_summaries.append(f"{label}\n{batch_text.strip()}")
            source_ranges.append(
                {
                    "file_name": batch["file_name"],
                    "page_start": batch["page_start"],
                    "page_end": batch["page_end"],
                    "page_number": batch["page_start"],
                    "chunk_id": first_chunk_id_by_page.get(
                        (batch["file_name"], batch["page_start"])
                    ),
                    "score": 1.0,
                    "text": batch_text.strip()[: settings.source_excerpt_chars],
                }
            )

        reduce_prompt = (
            f"Batch Summaries:\n{chr(10).join(batch_summaries)}\n\n"
            "Combine these batch summaries into one final summary with sections: "
            "Purpose, Main topics, Key points, Conclusions. Cite only valid [S#] labels."
            f"{lang_note}"
        )
        raw_summary, in_tok, out_tok = _call_llm(
            system_prompt=_REDUCE_SYSTEM_PROMPT,
            user_prompt=reduce_prompt,
            model_name=resolved_model,
            client=client,
        )
        total_input_tokens += in_tok
        total_output_tokens += out_tok
        batches_used = len(batches)
        steps_used = batches_used + 1

    cleaned_summary = _strip_invalid_citations(raw_summary, len(source_ranges))
    cited_indices = sorted(
        {
            int(num)
            for num in _CITATION_PATTERN.findall(raw_summary)
            if 1 <= int(num) <= len(source_ranges)
        }
    )
    citations = [
        {
            "file_name": source_ranges[idx - 1]["file_name"],
            "page_start": source_ranges[idx - 1]["page_start"],
            "page_end": source_ranges[idx - 1]["page_end"],
            "page_number": source_ranges[idx - 1]["page_number"],
            "chunk_id": source_ranges[idx - 1].get("chunk_id"),
        }
        for idx in cited_indices
    ]

    cost_usd = _compute_cost_usd(
        total_input_tokens,
        total_output_tokens,
        settings.price_input_per_mtok,
        settings.price_output_per_mtok,
    )

    with get_session(database_url) as session:
        session.add(
            Summary(
                doc_id=primary_doc_id,
                user_id=user_id,
                content_hash=content_hash,
                language=norm_lang,
                text=cleaned_summary,
                citations_json=json.dumps(citations),
            )
        )

    latency_ms = int((time.perf_counter() - start_time) * 1000)
    return {
        "summary": cleaned_summary,
        "answer": cleaned_summary,
        "refused": False,
        "refusal_reason": None,
        "citations": citations,
        "sources": source_ranges,
        "steps_used": steps_used,
        "batches_used": batches_used,
        "cached": False,
        "route_used": "summarize",
        "intent": "summarize",
        "best_score": None,
        "latency_ms": latency_ms,
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "cost_usd": cost_usd,
    }
