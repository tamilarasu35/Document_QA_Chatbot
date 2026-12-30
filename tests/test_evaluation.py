"""Tests for Phase 23 ingestion events, consistency check, query traces, and Evaluation API."""

import json
from pathlib import Path
from types import SimpleNamespace

import fakeredis
import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.db import IngestionEvent, QueryTrace, User, get_session, init_db
from app.ingest import index_document
from app.main import _runtime_overrides, app
from app.worker import configure_worker

TEST_SECRET = "evaluation-test-jwt-secret-32-chars-min!"
EXPECTED_STAGES = [
    "upload",
    "validate",
    "extract",
    "ocr",
    "chunk",
    "embed",
    "index",
    "ready",
]


def _make_pdf(path: Path, page_texts: list[str]) -> Path:
    """Create a multi-page PDF at path for offline evaluation tests."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 780), text)
    doc.save(str(path))
    doc.close()
    return path


def _semantic_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic embeddings where leave matches leave and off-topic queries miss."""
    vecs: list[list[float]] = []
    for text in texts:
        lower = text.lower()
        if "leave" in lower or "vacation" in lower:
            vecs.append([1.0, 0.0, 0.0])
        elif "france" in lower or "capital" in lower:
            vecs.append([0.0, 0.0, 1.0])
        else:
            vecs.append([0.0, 1.0, 0.0])
    return vecs


def _create_user(db_url: str, email: str) -> str:
    """Insert a user row directly for unit tests."""
    with get_session(db_url) as session:
        user = User(email=email, password_hash="unused")
        session.add(user)
        session.flush()
        return user.user_id


@pytest.fixture
def eval_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, Path]:
    """Configure isolated DB, Chroma, uploads, and page_images directories."""
    db_url = f"sqlite:///{(tmp_path / 'app.db').as_posix()}"
    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("PAGE_IMAGES_DIR", str(tmp_path / "page_images"))
    monkeypatch.setenv("OCR_ENABLED", "true")
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("MODEL_NAME", "claude-test-model")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("SCORE_THRESHOLD", "0.35")
    monkeypatch.setenv("JWT_SECRET", TEST_SECRET)
    init_db(db_url)
    return db_url, tmp_path


def test_three_page_pdf_writes_all_eight_stages_in_order_with_ok(
    eval_env: tuple[str, Path],
) -> None:
    """Indexing a 3-page native PDF records all 8 stages in order with status='ok'."""
    db_url, tmp_path = eval_env
    uid = _create_user(db_url, "stages@example.com")
    pdf_path = _make_pdf(
        tmp_path / "three.pdf",
        [
            "Page one leave policy.",
            "Page two expense policy.",
            "Page three security policy.",
        ],
    )
    doc = index_document(pdf_path, "three.pdf", embed_fn=_semantic_embed, user_id=uid)
    assert doc["status"] == "ready"

    with get_session(db_url) as session:
        events = session.scalars(
            select(IngestionEvent).where(IngestionEvent.doc_id == doc["doc_id"])
        ).all()

    assert [e.stage for e in events] == EXPECTED_STAGES
    assert all(e.status == "ok" for e in events)
    by_stage = {e.stage: json.loads(e.detail_json) for e in events}
    assert len(by_stage["upload"]["sha256"]) == 12
    assert by_stage["validate"]["page_count"] == 3
    assert by_stage["extract"]["pages_with_text"] == 3
    assert by_stage["index"]["match"] is True


def test_ocr_disabled_records_ocr_stage_as_skipped(
    eval_env: tuple[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """When OCR_ENABLED=false, the ocr ingestion event has status='skipped'."""
    db_url, tmp_path = eval_env
    monkeypatch.setenv("OCR_ENABLED", "false")
    uid = _create_user(db_url, "skipocr@example.com")
    pdf_path = _make_pdf(tmp_path / "skip.pdf", ["Text page."])
    doc = index_document(pdf_path, "skip.pdf", embed_fn=_semantic_embed, user_id=uid)

    with get_session(db_url) as session:
        ocr_event = session.scalar(
            select(IngestionEvent).where(
                IngestionEvent.doc_id == doc["doc_id"],
                IngestionEvent.stage == "ocr",
            )
        )
        assert ocr_event is not None
        assert ocr_event.status == "skipped"


def test_chroma_sqlite_mismatch_sets_index_stage_warning(
    eval_env: tuple[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A forced mismatch between Chroma and SQLite counts sets index stage status to 'warning'."""
    db_url, tmp_path = eval_env
    uid = _create_user(db_url, "mismatch@example.com")
    pdf_path = _make_pdf(tmp_path / "mm.pdf", ["Page one text.", "Page two text."])
    monkeypatch.setattr("app.ingest.count_chroma_chunks", lambda *_args, **_kwargs: 1)

    doc = index_document(pdf_path, "mm.pdf", embed_fn=_semantic_embed, user_id=uid)
    with get_session(db_url) as session:
        idx_event = session.scalar(
            select(IngestionEvent).where(
                IngestionEvent.doc_id == doc["doc_id"],
                IngestionEvent.stage == "index",
            )
        )
        assert idx_event is not None
        assert idx_event.status == "warning"
        detail = json.loads(idx_event.detail_json)
        assert detail["match"] is False
        assert detail["chroma_count"] == 1
        assert detail["sqlite_chunk_count"] == 2


def test_query_traces_refusal_reasons_evaluation_api_totals_and_isolation(
    eval_env: tuple[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify refusal_reason values, ordered pages/chunk_count, totals sum, and 404 isolation."""
    db_url, tmp_path = eval_env
    monkeypatch.setattr("app.embeddings.embed_texts", _semantic_embed)
    state = {"reply": "I don't know"}

    class _FakeMessages:
        def create(self, **_kwargs):
            return SimpleNamespace(
                content=[SimpleNamespace(text=state["reply"])],
                usage=SimpleNamespace(input_tokens=200, output_tokens=50),
            )

    monkeypatch.setattr(
        "app.answer.Anthropic",
        lambda api_key=None: SimpleNamespace(messages=_FakeMessages()),
    )

    configure_worker(connection=fakeredis.FakeRedis(), is_async=False)
    _runtime_overrides.clear()
    try:
        with TestClient(app) as client:
            client.post("/auth/register", json={"email": "ev_a@example.com", "password": "password123"})
            tok_a = client.post(
                "/auth/login", json={"email": "ev_a@example.com", "password": "password123"}
            ).json()["access_token"]
            headers_a = {"Authorization": f"Bearer {tok_a}"}

            client.post("/auth/register", json={"email": "ev_b@example.com", "password": "password123"})
            tok_b = client.post(
                "/auth/login", json={"email": "ev_b@example.com", "password": "password123"}
            ).json()["access_token"]
            headers_b = {"Authorization": f"Bearer {tok_b}"}

            sid = client.post("/sessions", headers=headers_a).json()["session_id"]

            # 1. no_hits (before any doc uploaded)
            r_no_hits = client.post(
                "/ask",
                json={"session_id": sid, "question": "Any policy?"},
                headers=headers_a,
            )
            assert r_no_hits.status_code == 200
            assert r_no_hits.json()["refused"] is True

            # Upload 2-page PDF
            pdf_path = _make_pdf(
                tmp_path / "hr.pdf",
                [
                    "Annual leave policy: full-time employees receive 20 leave days.",
                    "Sick leave policy: employees receive 10 sick leave days.",
                ],
            )
            up = client.post(
                "/documents",
                files={"file": ("hr.pdf", pdf_path.read_bytes(), "application/pdf")},
                headers=headers_a,
            )
            assert up.status_code == 202
            doc_id = up.json()["doc_id"]

            # 2. below_threshold
            r_low = client.post(
                "/ask",
                json={"session_id": sid, "question": "What is the capital of France?"},
                headers=headers_a,
            )
            assert r_low.json()["refused"] is True

            # 3. model_refused
            state["reply"] = "I don't know"
            r_mod = client.post(
                "/ask",
                json={"session_id": sid, "question": "How many leave days for Mars contractors?"},
                headers=headers_a,
            )
            assert r_mod.json()["refused"] is True

            # Check query_traces refusal_reason values directly
            with get_session(db_url) as session:
                traces = session.scalars(
                    select(QueryTrace).order_by(QueryTrace.created_at.asc())
                ).all()
                reasons = [t.refusal_reason for t in traces]
                assert "no_hits" in reasons
                assert "below_threshold" in reasons
                assert "model_refused" in reasons

            # Evaluation endpoint: pages ordered & chunk_count accurate
            eval_resp = client.get(f"/documents/{doc_id}/evaluation", headers=headers_a)
            assert eval_resp.status_code == 200
            ev = eval_resp.json()
            assert [p["page_number"] for p in ev["pages"]] == [1, 2]
            assert all(p["chunk_count"] == 1 for p in ev["pages"])
            assert ev["consistency"] == {"chroma": 2, "sqlite": 2, "match": True}
            assert [s["stage"] for s in ev["stages"]] == EXPECTED_STAGES

            # Queries endpoint & totals match exact sum
            q_resp = client.get(f"/documents/{doc_id}/queries?limit=20", headers=headers_a)
            assert q_resp.status_code == 200
            q_data = q_resp.json()
            trace_list = q_data["traces"]
            assert len(trace_list) == 2
            assert q_data["totals"]["total_queries"] == len(trace_list)
            assert q_data["totals"]["total_cost_usd"] == pytest.approx(
                sum(t["cost_usd"] for t in trace_list)
            )
            assert q_data["totals"]["avg_latency_ms"] == pytest.approx(
                sum(t["latency_ms"] for t in trace_list) / len(trace_list),
                abs=0.01,
            )

            trace_id = trace_list[0]["trace_id"]
            assert client.get(f"/queries/{trace_id}", headers=headers_a).status_code == 200

            # User B gets 404 for User A's evaluation, queries, and trace
            assert client.get(f"/documents/{doc_id}/evaluation", headers=headers_b).status_code == 404
            assert client.get(f"/documents/{doc_id}/queries", headers=headers_b).status_code == 404
            assert client.get(f"/queries/{trace_id}", headers=headers_b).status_code == 404
    finally:
        configure_worker(connection=None, is_async=None)
        _runtime_overrides.clear()
