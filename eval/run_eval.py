"""Offline evaluation runner comparing chunk sizes across retrieval and answer metrics."""

from __future__ import annotations

import argparse
import sys
import tempfile
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from anthropic import Anthropic
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.answer import _call_gemini_generate, _resolve_llm_provider, ask, build_context
from app.config import get_settings
from app.embeddings import embed_texts
from app.ingest import chunk_pages, extract_pages
from app.keyword_index import KeywordIndex
from app.retrieve import retrieve
from app.vector_store import add_chunks


class EvalBase(DeclarativeBase):
    """Separate SQLAlchemy declarative base for evaluation tables."""


class EvalQuestion(EvalBase):
    """Evaluation test set question."""

    __tablename__ = "eval_questions"

    question_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    expected_doc: Mapped[str | None] = mapped_column(String(255), nullable=True)
    expected_page: Mapped[int | None] = mapped_column(Integer, nullable=True)
    expected_answer: Mapped[str | None] = mapped_column(Text, nullable=True)


class EvalRun(EvalBase):
    """Aggregated evaluation run metrics for one chunk size."""

    __tablename__ = "eval_runs"

    run_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    chunk_size: Mapped[int] = mapped_column(Integer, nullable=False)
    top_k: Mapped[int] = mapped_column(Integer, nullable=False)
    hit_rate_at_k: Mapped[float] = mapped_column(Float, nullable=False)
    faithfulness: Mapped[float | None] = mapped_column(Float, nullable=True)
    avg_latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    avg_cost_usd: Mapped[float] = mapped_column(Float, nullable=False)
    run_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )


class EvalResult(EvalBase):
    """Per-question evaluation outcome linked to an EvalRun."""

    __tablename__ = "eval_results"

    result_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("eval_runs.run_id", ondelete="CASCADE"), nullable=False
    )
    question_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("eval_questions.question_id", ondelete="CASCADE"), nullable=False
    )
    hit: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    faithful: Mapped[str | None] = mapped_column(String(16), nullable=True)
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False)


def parse_chunk_sizes(raw_sizes: str) -> list[int]:
    """Parse comma-separated token chunk sizes from configuration."""
    return [int(part.strip()) for part in raw_sizes.split(",") if part.strip()]


def load_questions(csv_path: str | Path) -> list[dict[str, Any]]:
    """Load evaluation questions from CSV and normalize optional expected_file/page."""
    df = pd.read_csv(csv_path, dtype=str).fillna("")
    questions: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        expected_file = str(row.get("expected_file", "")).strip()
        raw_page = str(row.get("expected_page", "")).strip()
        expected_page = int(raw_page) if raw_page else None
        is_answerable = bool(expected_file) and expected_page is not None
        questions.append(
            {
                "question_id": str(row.get("question_id", "")).strip(),
                "question": str(row.get("question", "")).strip(),
                "expected_file": expected_file,
                "expected_page": expected_page,
                "expected_answer": str(row.get("expected_answer", "")).strip(),
                "is_answerable": is_answerable,
            }
        )
    return questions


def is_hit_at_k(
    hits: list[dict[str, Any]],
    expected_file: str,
    expected_page: int | None,
    k: int = 5,
) -> bool | None:
    """Return True/False for answerable questions, or None for unanswerable questions."""
    if not expected_file or expected_page is None:
        return None
    for hit in hits[:k]:
        if (
            str(hit.get("file_name", "")).strip() == expected_file
            and int(hit.get("page_number", -1)) == expected_page
        ):
            return True
    return False


def is_refusal_correct(is_answerable: bool, refused: bool) -> bool:
    """Return True when refusal behavior matches answerability."""
    return (not refused) if is_answerable else bool(refused)


def compute_summary_metrics(
    rows: list[dict[str, Any]],
    chunk_size_tokens: int,
) -> dict[str, Any]:
    """Aggregate hit_rate_at_5, refusal_accuracy, latency, cost, and top score."""
    total = len(rows)
    answerable_rows = [r for r in rows if r.get("is_answerable")]
    unanswerable_rows = [r for r in rows if not r.get("is_answerable")]

    hit_rate_at_5 = (
        sum(1 for r in answerable_rows if r.get("hit") is True) / len(answerable_rows)
        if answerable_rows
        else 0.0
    )
    refusal_accuracy = (
        sum(1 for r in rows if r.get("refusal_correct") is True) / total
        if total
        else 0.0
    )
    avg_latency_ms = (
        sum(float(r.get("latency_ms", 0)) for r in rows) / total if total else 0.0
    )
    avg_cost_usd = (
        sum(float(r.get("cost_usd", 0.0)) for r in rows) / total if total else 0.0
    )
    avg_top_score = (
        sum(float(r.get("top_score", 0.0)) for r in rows) / total if total else 0.0
    )

    judged_rows = [r for r in rows if r.get("faithful") in ("yes", "no")]
    faithfulness_rate: float | None = (
        sum(1 for r in judged_rows if r.get("faithful") == "yes") / len(judged_rows)
        if judged_rows
        else None
    )

    return {
        "chunk_size_tokens": chunk_size_tokens,
        "total_questions": total,
        "answerable_questions": len(answerable_rows),
        "unanswerable_questions": len(unanswerable_rows),
        "hit_rate_at_5": round(hit_rate_at_5, 4),
        "refusal_accuracy": round(refusal_accuracy, 4),
        "avg_latency_ms": round(avg_latency_ms, 2),
        "avg_cost_usd": round(avg_cost_usd, 6),
        "avg_top_score": round(avg_top_score, 4),
        "faithfulness_rate": (
            round(faithfulness_rate, 4) if faithfulness_rate is not None else None
        ),
    }


def judge_faithfulness(
    question: str,
    answer: str,
    citations: list[dict[str, Any]],
    *,
    client: Any | None = None,
) -> str:
    """Ask the configured LLM whether every claim in answer is supported by cited sources."""
    settings = get_settings()
    sources_text = build_context(citations)
    prompt = (
        "Check if every factual claim in the Answer is fully supported by the Sources.\n"
        "Reply with exactly one word: yes or no.\n\n"
        f"Question: {question}\n\n"
        f"Sources:\n{sources_text}\n\n"
        f"Answer: {answer}"
    )
    provider = _resolve_llm_provider(settings.model_name, settings.llm_provider)
    if client is None and provider == "gemini":
        if not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY must be set when running --judge with Gemini.")
        text, _, _ = _call_gemini_generate(
            model_name=settings.model_name,
            max_tokens=10,
            system_prompt="You are a strict citation verification judge.",
            user_prompt=prompt,
            api_key=settings.gemini_api_key,
            base_url=settings.gemini_base_url,
        )
        return "yes" if text.strip().lower().startswith("yes") else "no"

    if client is None and not settings.anthropic_api_key:
        raise ValueError("ANTHROPIC_API_KEY must be set when running --judge.")

    anthropic_client = (
        client if client is not None else Anthropic(api_key=settings.anthropic_api_key)
    )
    response = anthropic_client.messages.create(
        model=settings.model_name,
        max_tokens=10,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(getattr(b, "text", "") for b in getattr(response, "content", [])).strip().lower()
    return "yes" if text.startswith("yes") else "no"


def _sqlite_db_path_if_exists(database_url: str) -> Path | None:
    """Return the SQLite file Path if database_url points to an existing local file."""
    prefix = "sqlite:///"
    if not database_url.startswith(prefix) or database_url.endswith(":memory:"):
        return None
    db_path = Path(database_url[len(prefix) :])
    return db_path if db_path.is_file() else None


def _log_eval_to_db(
    database_url: str,
    questions: list[dict[str, Any]],
    summary: dict[str, Any],
    rows: list[dict[str, Any]],
    top_k: int,
) -> None:
    """Log evaluation questions, run summary, and per-question outcomes if DB exists."""
    if _sqlite_db_path_if_exists(database_url) is None:
        return

    engine = create_engine(database_url, future=True)
    EvalBase.metadata.create_all(engine)

    with Session(engine) as session:
        for q in questions:
            if session.get(EvalQuestion, q["question_id"]) is None:
                session.add(
                    EvalQuestion(
                        question_id=q["question_id"],
                        question=q["question"],
                        expected_doc=q["expected_file"] or None,
                        expected_page=q["expected_page"],
                        expected_answer=q["expected_answer"] or None,
                    )
                )
        session.flush()

        run = EvalRun(
            chunk_size=int(summary["chunk_size_tokens"]),
            top_k=top_k,
            hit_rate_at_k=float(summary["hit_rate_at_5"]),
            faithfulness=summary["faithfulness_rate"],
            avg_latency_ms=float(summary["avg_latency_ms"]),
            avg_cost_usd=float(summary["avg_cost_usd"]),
        )
        session.add(run)
        session.flush()

        for row in rows:
            session.add(
                EvalResult(
                    run_id=run.run_id,
                    question_id=row["question_id"],
                    hit=row["hit"],
                    faithful=row.get("faithful") or None,
                    latency_ms=int(row["latency_ms"]),
                )
            )
        session.commit()


def run_evaluation(
    questions_path: str | Path | None = None,
    samples_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    *,
    retrieval_mode: str | None = None,
    use_judge: bool = False,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    llm_client: Any | None = None,
    judge_fn: Callable[[str, str, list[dict[str, Any]]], str] | None = None,
    database_url: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run chunk-size evaluation across sample PDFs and write detailed/summary CSVs."""
    settings = get_settings()
    resolved_mode = (
        settings.retrieval_mode if retrieval_mode is None else retrieval_mode
    ).strip().lower()
    if resolved_mode not in {"vector", "hybrid"}:
        raise ValueError(
            f"Unsupported retrieval mode '{resolved_mode}'. Use 'vector' or 'hybrid'."
        )
    resolved_questions = Path(
        settings.eval_questions_path if questions_path is None else questions_path
    )
    resolved_samples = Path(settings.samples_dir if samples_dir is None else samples_dir)
    resolved_output = Path(settings.eval_results_dir if output_dir is None else output_dir)
    resolved_db_url = settings.database_url if database_url is None else database_url

    pdf_paths = sorted(resolved_samples.glob("*.pdf")) if resolved_samples.exists() else []
    if not pdf_paths:
        raise FileNotFoundError(
            f"No sample PDFs found in '{resolved_samples}'. Add sample PDFs before running evaluation."
        )

    questions = load_questions(resolved_questions)
    if any(q["question"].startswith("TODO:") for q in questions):
        raise ValueError(
            f"'{resolved_questions}' still contains TODO placeholder questions. "
            "Replace them with real questions for your sample PDFs."
        )

    chunk_sizes = parse_chunk_sizes(settings.eval_chunk_sizes)
    embedder = embed_texts if embed_fn is None else embed_fn
    eval_top_k = 5

    extracted_docs = [extract_pages(pdf, pdf.name) for pdf in pdf_paths]
    question_texts = [q["question"] for q in questions]
    question_vecs = embedder(question_texts) if question_texts else []
    q_vec_map = dict(zip(question_texts, question_vecs, strict=False))
    detailed_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for chunk_tokens in chunk_sizes:
        chunk_chars = chunk_tokens * settings.chars_per_token
        overlap_chars = round(chunk_chars * settings.chunk_overlap_ratio)
        collection_name = f"eval_{chunk_tokens}"

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_chroma:
            all_chunks: list[dict[str, Any]] = []
            for pages in extracted_docs:
                all_chunks.extend(
                    chunk_pages(pages, chunk_size=chunk_chars, chunk_overlap=overlap_chars)
                )

            if all_chunks:
                vectors = embedder([c["text"] for c in all_chunks])
                add_chunks(
                    all_chunks,
                    vectors,
                    persist_dir=tmp_chroma,
                    collection_name=collection_name,
                )
            kw_index = KeywordIndex(all_chunks)

            run_rows: list[dict[str, Any]] = []
            for q in questions:
                hits = retrieve(
                    q["question"],
                    k=eval_top_k,
                    mode=resolved_mode,
                    embed_fn=lambda texts, _m=q_vec_map: [_m[t] for t in texts],
                    persist_dir=tmp_chroma,
                    collection_name=collection_name,
                    keyword_index=kw_index,
                )
                result = ask(
                    q["question"],
                    k=eval_top_k,
                    retrieve_fn=lambda *_args, _hits=hits, **_kwargs: _hits,
                    client=llm_client,
                )

                hit = is_hit_at_k(
                    hits,
                    q["expected_file"],
                    q["expected_page"],
                    k=eval_top_k,
                )
                refusal_ok = is_refusal_correct(q["is_answerable"], result["refused"])

                faithful_val = ""
                if use_judge and not result["refused"] and result["citations"]:
                    if judge_fn is not None:
                        faithful_val = judge_fn(
                            q["question"], result["answer"], result["citations"]
                        )
                    else:
                        faithful_val = judge_faithfulness(
                            q["question"],
                            result["answer"],
                            result["citations"],
                            client=llm_client,
                        )

                row = {
                    "retrieval_mode": resolved_mode,
                    "chunk_size_tokens": chunk_tokens,
                    "chunk_size_chars": chunk_chars,
                    "chunk_overlap_chars": overlap_chars,
                    "question_id": q["question_id"],
                    "question": q["question"],
                    "is_answerable": q["is_answerable"],
                    "expected_file": q["expected_file"],
                    "expected_page": q["expected_page"] if q["expected_page"] is not None else "",
                    "hit": hit,
                    "refused": result["refused"],
                    "refusal_correct": refusal_ok,
                    "top_score": round(float(result["best_score"]), 4),
                    "latency_ms": int(result["latency_ms"]),
                    "cost_usd": round(float(result["cost_usd"]), 6),
                    "faithful": faithful_val,
                    "answer": result["answer"],
                }
                run_rows.append(row)
                detailed_rows.append(row)

            summary = {"retrieval_mode": resolved_mode, **compute_summary_metrics(run_rows, chunk_tokens)}
            summary_rows.append(summary)
            _log_eval_to_db(resolved_db_url, questions, summary, run_rows, eval_top_k)

    resolved_output.mkdir(parents=True, exist_ok=True)
    detailed_df = pd.DataFrame(detailed_rows)
    summary_df = pd.DataFrame(summary_rows)

    detailed_path = resolved_output / "results_detailed.csv"
    summary_path = resolved_output / "results_summary.csv"
    if detailed_path.exists():
        try:
            existing_detailed = pd.read_csv(detailed_path)
            if "retrieval_mode" in existing_detailed.columns:
                kept = existing_detailed[existing_detailed["retrieval_mode"] != resolved_mode]
                detailed_df = pd.concat([kept, detailed_df], ignore_index=True)
        except (OSError, ValueError):
            pass
    if summary_path.exists():
        try:
            existing_summary = pd.read_csv(summary_path)
            if "retrieval_mode" in existing_summary.columns:
                kept = existing_summary[existing_summary["retrieval_mode"] != resolved_mode]
                summary_df = pd.concat([kept, summary_df], ignore_index=True)
        except (OSError, ValueError):
            pass

    detailed_df.to_csv(detailed_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    return detailed_df, summary_df


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for eval/run_eval.py."""
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Evaluate DocQA retrieval and answer quality across chunk sizes (300, 500, 800 tokens)."
    )
    parser.add_argument(
        "--questions",
        default=settings.eval_questions_path,
        help="Path to evaluation questions CSV.",
    )
    parser.add_argument(
        "--samples-dir",
        default=settings.samples_dir,
        help="Directory containing sample PDFs to index.",
    )
    parser.add_argument(
        "--output-dir",
        default=settings.eval_results_dir,
        help="Directory to write results_detailed.csv and results_summary.csv.",
    )
    parser.add_argument(
        "--retrieval",
        choices=["vector", "hybrid"],
        default=settings.retrieval_mode,
        help="Retrieval mode to evaluate (vector or hybrid).",
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help="Use Claude to judge answer faithfulness against cited sources (off by default).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for running the evaluation suite."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    _, summary_df = run_evaluation(
        questions_path=args.questions,
        samples_dir=args.samples_dir,
        output_dir=args.output_dir,
        retrieval_mode=args.retrieval,
        use_judge=args.judge,
    )
    print("\nEvaluation Summary:")
    print(summary_df.to_string(index=False))
    if not summary_df.empty and "retrieval_mode" in summary_df.columns:
        print("\nhit@5 by retrieval mode:")
        for mode_name, group in summary_df.groupby("retrieval_mode", sort=False):
            mean_hit = float(group["hit_rate_at_5"].mean())
            print(f"  {mode_name}: avg_hit@5={mean_hit:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
