"""Study question generation with JSON validation, single retry, and citation verification."""

import json
import re
import time
import uuid
from collections import defaultdict
from typing import Any

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select

from app.config import get_settings
from app.db import Chunk, Document, GeneratedQuestion, Page, get_session
from app.keyword_index import tokenize
from app.summarize import _build_page_batches, _call_llm, _compute_cost_usd

_FENCE_PATTERN = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "are",
        "with",
        "this",
        "that",
        "from",
        "have",
        "was",
        "were",
        "been",
        "has",
        "had",
        "into",
        "onto",
        "about",
        "than",
        "then",
        "will",
        "would",
        "could",
        "should",
        "can",
        "may",
        "not",
        "but",
        "its",
        "their",
        "your",
        "our",
        "you",
        "they",
        "them",
        "who",
        "what",
        "when",
        "where",
        "why",
        "how",
        "all",
        "any",
        "each",
        "which",
        "while",
        "such",
        "also",
        "only",
        "more",
        "most",
        "some",
        "very",
    }
)

_SYSTEM_PROMPT = (
    "You are a study-question generator. Generate practice questions strictly grounded in the provided pages. "
    "Return JSON ONLY (no markdown fences or commentary) as an array of objects with exactly these keys: "
    'question (string), answer (string), cite_page (integer page number), file_name (string), difficulty (string). '
    "Every answer must directly quote or reuse key terms from the cited page."
)


class QuestionGenerationError(RuntimeError):
    """Raised when the model fails to return valid study question JSON after retry."""


class GeneratedQuestionItem(BaseModel):
    """Validated schema for a single generated study question."""

    question: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)
    cite_page: int = Field(..., ge=1)
    file_name: str = Field(..., min_length=1)
    difficulty: str = Field(..., min_length=1)


def _meaningful_words(text: str) -> set[str]:
    """Extract normalized meaningful words (English >=3 chars non-stopword, Tamil >=2 chars)."""
    words: set[str] = set()
    for token in tokenize(text):
        is_tamil = any("\u0b80" <= ch <= "\u0bff" for ch in token)
        if is_tamil:
            if len(token) >= 2:
                words.add(token)
        elif len(token) >= 3 and token not in _STOPWORDS:
            words.add(token)
    return words


def _parse_questions_json(raw_text: str) -> list[GeneratedQuestionItem]:
    """Parse and Pydantic-validate a JSON array of GeneratedQuestionItem entries."""
    cleaned = _FENCE_PATTERN.sub("", raw_text.strip()).strip()
    data = json.loads(cleaned)
    if not isinstance(data, list):
        raise TypeError("Expected a JSON array of question objects.")
    return [GeneratedQuestionItem.model_validate(item) for item in data]


def _request_batch_questions(
    *,
    prompt: str,
    model_name: str,
    client: Any | None,
) -> tuple[list[GeneratedQuestionItem], int, int]:
    """Call LLM for one batch and retry once on invalid JSON or schema errors."""
    total_in = 0
    total_out = 0
    last_error: Exception | None = None

    for attempt in range(2):
        current_prompt = (
            prompt
            if attempt == 0
            else (
                f"{prompt}\n\n"
                "Your previous output was not valid JSON matching the required schema. "
                "Return ONLY a valid JSON array with keys: question, answer, cite_page, file_name, difficulty."
            )
        )
        raw_reply, in_tok, out_tok = _call_llm(
            system_prompt=_SYSTEM_PROMPT,
            user_prompt=current_prompt,
            model_name=model_name,
            client=client,
        )
        total_in += in_tok
        total_out += out_tok
        try:
            items = _parse_questions_json(raw_reply)
            return items, total_in, total_out
        except (TypeError, ValueError, json.JSONDecodeError, ValidationError) as exc:
            last_error = exc

    raise QuestionGenerationError(
        "Could not generate valid study questions because the model returned invalid JSON twice."
    ) from last_error


def generate_questions(
    doc_id: str,
    user_id: str | None = None,
    count: int = 10,
    difficulty: str = "medium",
    language: str = "en",
    page_start: int | None = None,
    page_end: int | None = None,
    *,
    client: Any | None = None,
    model_name: str | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Generate, verify, and persist study questions for a document or page range."""
    start_time = time.perf_counter()
    if count < 1 or count > 30:
        raise ValueError("count must be between 1 and 30.")
    norm_difficulty = difficulty.strip().lower()
    if norm_difficulty not in {"easy", "medium", "hard"}:
        raise ValueError("difficulty must be one of: easy, medium, hard.")
    norm_language = language.strip().lower()
    if norm_language not in {"en", "ta"}:
        raise ValueError("language must be one of: en, ta.")
    if page_start is not None and page_start < 1:
        raise ValueError("page_start must be >= 1.")
    if page_end is not None and page_end < 1:
        raise ValueError("page_end must be >= 1.")
    if page_start is not None and page_end is not None and page_start > page_end:
        raise ValueError("page_start must not be greater than page_end.")

    settings = get_settings()
    resolved_model = settings.model_name if model_name is None else model_name

    with get_session(database_url) as session:
        doc_stmt = select(Document).where(Document.doc_id == doc_id)
        if user_id is not None:
            doc_stmt = doc_stmt.where(Document.user_id == user_id)
        else:
            doc_stmt = doc_stmt.where(Document.user_id.is_(None))
        doc = session.scalar(doc_stmt)
        if doc is None:
            raise FileNotFoundError("Document not found.")

        file_name = doc.file_name
        doc_page_count = int(doc.page_count or 0)
        if doc_page_count > 0:
            if page_start is not None and page_start > doc_page_count:
                raise ValueError(
                    f"page_start ({page_start}) exceeds document page count ({doc_page_count})."
                )
            if page_end is not None and page_end > doc_page_count:
                raise ValueError(
                    f"page_end ({page_end}) exceeds document page count ({doc_page_count})."
                )

        chunk_stmt = (
            select(Page.page_number, Chunk.chunk_index, Chunk.text)
            .join(Page, Page.page_id == Chunk.page_id)
            .where(Chunk.doc_id == doc_id)
        )
        if page_start is not None:
            chunk_stmt = chunk_stmt.where(Page.page_number >= page_start)
        if page_end is not None:
            chunk_stmt = chunk_stmt.where(Page.page_number <= page_end)
        chunk_rows = session.execute(
            chunk_stmt.order_by(Page.page_number.asc(), Chunk.chunk_index.asc())
        ).all()

    if not chunk_rows:
        raise ValueError("No extractable text found for the selected document/page range.")

    page_parts: dict[int, list[str]] = defaultdict(list)
    total_chars = 0
    for row in chunk_rows:
        text_val = str(row.text)
        page_parts[int(row.page_number)].append(text_val)
        total_chars += len(text_val)

    page_text_by_num: dict[int, str] = {
        pnum: "\n".join(parts) for pnum, parts in sorted(page_parts.items())
    }
    valid_pages = set(page_text_by_num.keys())
    page_words_by_num: dict[int, set[str]] = {
        pnum: _meaningful_words(ptext) for pnum, ptext in page_text_by_num.items()
    }

    sorted_entries = list(page_text_by_num.items())
    if total_chars <= settings.summary_direct_char_limit:
        batches = [
            {
                "file_name": file_name,
                "page_start": sorted_entries[0][0],
                "page_end": sorted_entries[-1][0],
                "text": "\n\n".join(f"Page {pnum}:\n{ptext}" for pnum, ptext in sorted_entries),
            }
        ]
    else:
        batches = _build_page_batches(
            {file_name: sorted_entries},
            settings.summary_pages_per_batch,
        )

    lang_directive = (
        "Write all questions and answers in Tamil (language=ta)."
        if norm_language == "ta"
        else "Write all questions and answers in English (language=en)."
    )

    total_input_tokens = 0
    total_output_tokens = 0
    raw_items: list[GeneratedQuestionItem] = []

    for batch in batches:
        prompt = (
            f"Document: {file_name}\n"
            f"Pages: {batch['page_start']}-{batch['page_end']}\n"
            f"Difficulty: {norm_difficulty}\n"
            f"Language: {norm_language} — {lang_directive}\n"
            f"Generate up to {count} study questions from these pages.\n\n"
            f"Content:\n{batch['text']}"
        )
        batch_items, in_tok, out_tok = _request_batch_questions(
            prompt=prompt,
            model_name=resolved_model,
            client=client,
        )
        total_input_tokens += in_tok
        total_output_tokens += out_tok
        raw_items.extend(batch_items)

    # Verification pass: cited page must exist AND answer must share >= 3 meaningful words with that page
    verified: list[dict[str, Any]] = []
    dropped_count = 0

    for item in raw_items:
        if item.cite_page not in valid_pages:
            dropped_count += 1
            continue
        answer_words = _meaningful_words(item.answer)
        overlap = answer_words & page_words_by_num[item.cite_page]
        if len(overlap) < 3:
            dropped_count += 1
            continue
        verified.append(
            {
                "question": item.question.strip(),
                "answer": item.answer.strip(),
                "cite_page": int(item.cite_page),
                "file_name": file_name,
                "difficulty": norm_difficulty,
                "language": norm_language,
            }
        )

    final_questions = verified[:count]
    set_id = str(uuid.uuid4())
    effective_start = page_start if page_start is not None else sorted_entries[0][0]
    effective_end = page_end if page_end is not None else sorted_entries[-1][0]

    if final_questions:
        with get_session(database_url) as session:
            for q in final_questions:
                row = GeneratedQuestion(
                    set_id=set_id,
                    doc_id=doc_id,
                    user_id=user_id,
                    page_start=effective_start,
                    page_end=effective_end,
                    difficulty=norm_difficulty,
                    language=norm_language,
                    question=q["question"],
                    answer=q["answer"],
                    cite_page=q["cite_page"],
                )
                session.add(row)
                session.flush()
                q["question_id"] = row.question_id

    cost_usd = _compute_cost_usd(
        total_input_tokens,
        total_output_tokens,
        settings.price_input_per_mtok,
        settings.price_output_per_mtok,
    )
    latency_ms = int((time.perf_counter() - start_time) * 1000)

    return {
        "set_id": set_id,
        "doc_id": doc_id,
        "file_name": file_name,
        "questions": final_questions,
        "dropped_count": dropped_count,
        "latency_ms": latency_ms,
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "cost_usd": cost_usd,
    }
