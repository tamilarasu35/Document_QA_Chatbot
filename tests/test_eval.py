"""Tests for Phase 5 evaluation metrics, CSV generation, judge flag, and DB logging."""

import csv
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from app.db import init_db
from eval.run_eval import (
    EvalQuestion,
    EvalResult,
    EvalRun,
    compute_summary_metrics,
    is_hit_at_k,
    is_refusal_correct,
    run_evaluation,
)


def _create_sample_pdf(path: Path, page_texts: list[str]) -> Path:
    """Create a multi-page PDF at path for offline evaluation tests."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(72, 72, 520, 750), text)
    doc.save(str(path))
    doc.close()
    return path


def test_compute_summary_metrics_handmade_results() -> None:
    """Verify hit_rate_at_5 (2/3 = 0.6667), refusal_accuracy, avg latency, cost, and score."""
    rows = [
        {
            "is_answerable": True,
            "hit": True,
            "refusal_correct": True,
            "latency_ms": 100,
            "cost_usd": 0.002,
            "top_score": 0.80,
            "faithful": "yes",
        },
        {
            "is_answerable": True,
            "hit": True,
            "refusal_correct": True,
            "latency_ms": 200,
            "cost_usd": 0.004,
            "top_score": 0.70,
            "faithful": "no",
        },
        {
            "is_answerable": True,
            "hit": False,
            "refusal_correct": False,
            "latency_ms": 300,
            "cost_usd": 0.006,
            "top_score": 0.30,
            "faithful": "",
        },
        {
            "is_answerable": False,
            "hit": None,
            "refusal_correct": True,
            "latency_ms": 20,
            "cost_usd": 0.0,
            "top_score": 0.20,
            "faithful": "",
        },
    ]

    summary = compute_summary_metrics(rows, chunk_size_tokens=500)
    assert summary["chunk_size_tokens"] == 500
    assert summary["answerable_questions"] == 3
    assert summary["unanswerable_questions"] == 1
    assert summary["hit_rate_at_5"] == pytest.approx(2 / 3, abs=1e-4)
    assert summary["refusal_accuracy"] == pytest.approx(0.75, abs=1e-4)
    assert summary["avg_latency_ms"] == pytest.approx(155.0, abs=1e-2)
    assert summary["avg_cost_usd"] == pytest.approx(0.003, abs=1e-6)
    assert summary["avg_top_score"] == pytest.approx(0.5, abs=1e-4)
    assert summary["faithfulness_rate"] == pytest.approx(0.5, abs=1e-4)


def test_hit_and_refusal_helpers() -> None:
    """Verify hit@k matching and refusal correctness helpers."""
    hits = [
        {"file_name": "a.pdf", "page_number": 1},
        {"file_name": "a.pdf", "page_number": 2},
    ]
    assert is_hit_at_k(hits, "a.pdf", 2, k=5) is True
    assert is_hit_at_k(hits, "a.pdf", 3, k=5) is False
    assert is_hit_at_k(hits, "", None, k=5) is None

    assert is_refusal_correct(True, False) is True
    assert is_refusal_correct(True, True) is False
    assert is_refusal_correct(False, True) is True
    assert is_refusal_correct(False, False) is False


def test_run_evaluation_writes_csvs_logs_db_and_supports_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run full mocked evaluation across [300, 500, 800] and verify CSVs, --judge, and DB logs."""
    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    monkeypatch.setenv("EVAL_CHUNK_SIZES", "300,500,800")
    monkeypatch.setenv("SCORE_THRESHOLD", "0.35")

    samples_dir = tmp_path / "samples"
    samples_dir.mkdir()
    _create_sample_pdf(
        samples_dir / "policy.pdf",
        [
            "Leave policy: employees get 20 days of annual leave.",
            "Refund policy: invoices are refunded within 14 days.",
        ],
    )

    questions_csv = tmp_path / "questions.csv"
    with questions_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["question_id", "question", "expected_file", "expected_page", "expected_answer"]
        )
        writer.writerow(["Q1", "How many annual leave days?", "policy.pdf", "1", "20 days"])
        writer.writerow(["Q2", "What is the CEO's dog name?", "", "", "I don't know"])

    db_path = tmp_path / "app.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    init_db(db_url)

    def _fake_embed(texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for t in texts:
            lower = t.lower()
            if "leave" in lower:
                vectors.append([1.0, 0.0, 0.0])
            elif "refund" in lower:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return vectors

    class _FakeMessages:
        def create(self, **kwargs) -> SimpleNamespace:
            return SimpleNamespace(
                content=[SimpleNamespace(text="Employees get 20 days [S1].")],
                usage=SimpleNamespace(input_tokens=100, output_tokens=20),
            )

    fake_llm = SimpleNamespace(messages=_FakeMessages())
    output_dir = tmp_path / "eval_out"

    detailed_df, summary_df = run_evaluation(
        questions_path=questions_csv,
        samples_dir=samples_dir,
        output_dir=output_dir,
        use_judge=True,
        embed_fn=_fake_embed,
        llm_client=fake_llm,
        judge_fn=lambda _q, _a, _c: "yes",
        database_url=db_url,
    )

    assert len(summary_df) == 3
    assert list(summary_df["chunk_size_tokens"]) == [300, 500, 800]
    assert len(detailed_df) == 6
    assert (output_dir / "results_detailed.csv").is_file()
    assert (output_dir / "results_summary.csv").is_file()
    assert all(row["hit_rate_at_5"] == 1.0 for row in summary_df.to_dict(orient="records"))
    assert all(row["refusal_accuracy"] == 1.0 for row in summary_df.to_dict(orient="records"))
    assert all(row["faithfulness_rate"] == 1.0 for row in summary_df.to_dict(orient="records"))

    engine = create_engine(db_url, future=True)
    with Session(engine) as session:
        assert session.scalar(select(func.count(EvalQuestion.question_id))) == 2
        assert session.scalar(select(func.count(EvalRun.run_id))) == 3
        assert session.scalar(select(func.count(EvalResult.result_id))) == 6
