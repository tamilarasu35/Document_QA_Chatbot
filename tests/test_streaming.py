"""Tests for Phase 12 SSE streaming answers via POST /ask/stream."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import fakeredis
import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.db import Message, get_session, init_db
from app.main import _runtime_overrides, app
from app.worker import configure_worker

TEST_JWT_SECRET = "streaming-test-jwt-secret-32-chars-min!!"


def _make_pdf_bytes(page_texts: list[str]) -> bytes:
    """Create an in-memory PDF byte payload using PyMuPDF."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(72, 72, 520, 750), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _fake_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic embeddings where leave matches leave queries and unrelated queries miss."""
    vectors: list[list[float]] = []
    for text in texts:
        lower = text.lower()
        if "leave" in lower or "vacation" in lower:
            vectors.append([1.0, 0.0, 0.0])
        elif "capital" in lower or "france" in lower:
            vectors.append([0.0, 0.0, 1.0])
        else:
            vectors.append([0.0, 1.0, 0.0])
    return vectors


def _parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    """Parse raw SSE text into a list of (event_name, json_payload) tuples."""
    events: list[tuple[str, dict]] = []
    event_name = "message"
    data_lines: list[str] = []
    for line in raw_text.splitlines():
        if line == "":
            if data_lines:
                events.append((event_name, json.loads("\n".join(data_lines))))
            event_name = "message"
            data_lines = []
        elif line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].strip())
    if data_lines:
        events.append((event_name, json.loads("\n".join(data_lines))))
    return events


@pytest.fixture
def stream_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Return TestClient and controllable fake Anthropic streaming state."""
    db_url = f"sqlite:///{(tmp_path / 'app.db').as_posix()}"
    chroma_dir = tmp_path / "chroma"
    upload_dir = tmp_path / "uploads"
    page_images_dir = tmp_path / "page_images"

    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("CHROMA_DIR", str(chroma_dir))
    monkeypatch.setenv("CHROMA_COLLECTION", "docs")
    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("PAGE_IMAGES_DIR", str(page_images_dir))
    monkeypatch.setenv("JWT_SECRET", TEST_JWT_SECRET)
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("MODEL_NAME", "claude-test-model")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    monkeypatch.setenv("SCORE_THRESHOLD", "0.35")
    monkeypatch.setenv("OCR_ENABLED", "false")
    monkeypatch.setattr("app.embeddings.embed_texts", _fake_embed)

    state = {
        "deltas": ["Employees ", "receive 20 days ", "of leave [S1]."],
        "called": False,
        "raise_mid_stream": False,
        "input_tokens": 250,
        "output_tokens": 30,
    }

    class _FakeStream:
        @property
        def text_stream(self) -> Iterator[str]:
            for idx, delta in enumerate(state["deltas"]):
                if state["raise_mid_stream"] and idx == 1:
                    raise RuntimeError("Upstream stream dropped")
                yield delta

        def get_final_message(self) -> SimpleNamespace:
            return SimpleNamespace(
                usage=SimpleNamespace(
                    input_tokens=state["input_tokens"],
                    output_tokens=state["output_tokens"],
                )
            )

    class _FakeMessages:
        @contextmanager
        def stream(self, **_kwargs):
            state["called"] = True
            yield _FakeStream()

        def create(self, **_kwargs):
            state["called"] = True
            return SimpleNamespace(
                content=[SimpleNamespace(text="".join(state["deltas"]))],
                usage=SimpleNamespace(
                    input_tokens=state["input_tokens"],
                    output_tokens=state["output_tokens"],
                ),
            )

    monkeypatch.setattr(
        "app.answer.Anthropic",
        lambda api_key=None: SimpleNamespace(messages=_FakeMessages()),
    )

    configure_worker(connection=fakeredis.FakeRedis(), is_async=False)
    _runtime_overrides.clear()
    init_db(db_url)
    try:
        with TestClient(app) as client:
            client.post("/auth/register", json={"email": "st@example.com", "password": "password123"})
            token = client.post(
                "/auth/login", json={"email": "st@example.com", "password": "password123"}
            ).json()["access_token"]
            client.headers.update({"Authorization": f"Bearer {token}"})
            yield client, state, db_url
    finally:
        configure_worker(connection=None, is_async=None)
        _runtime_overrides.clear()


def test_stream_events_arrive_in_order_and_persist_after_done(stream_env) -> None:
    """POST /ask/stream emits sources, token..., done and saves messages after completion."""
    client, state, db_url = stream_env
    pdf_bytes = _make_pdf_bytes(["Annual leave policy: employees receive 20 days."])
    assert (
        client.post(
            "/documents",
            files={"file": ("Leave.pdf", pdf_bytes, "application/pdf")},
        ).status_code
        == 202
    )
    sid = client.post("/sessions").json()["session_id"]

    resp = client.post(
        "/ask/stream",
        json={"session_id": sid, "question": "How many annual leave days?"},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    events = _parse_sse(resp.text)
    event_names = [name for name, _payload in events]
    assert event_names[0] == "sources"
    assert event_names[-1] == "done"
    assert event_names[1:-1] == ["token", "token", "token"]
    assert state["called"] is True

    sources = events[0][1]["sources"]
    assert len(sources) == 1
    assert sources[0]["rank"] == 1
    assert sources[0]["file_name"] == "Leave.pdf"
    assert sources[0]["page_number"] == 1
    assert sources[0]["chunk_id"]
    assert len(sources[0]["text"]) <= 300

    tokens = [payload["text"] for name, payload in events if name == "token"]
    assert "".join(tokens) == "Employees receive 20 days of leave [S1]."

    done = events[-1][1]
    assert done["refused"] is False
    assert done["message_id"]
    assert len(done["citations"]) == 1
    assert done["citations"][0]["chunk_id"] == sources[0]["chunk_id"]
    assert done["citations"][0]["file_name"] == "Leave.pdf"
    assert done["citations"][0]["page_number"] == 1
    assert isinstance(done["latency_ms"], int)
    assert isinstance(done["cost_usd"], float)

    with get_session(db_url) as session:
        msgs = session.scalars(select(Message).where(Message.session_id == sid)).all()
        assert [m.role for m in msgs] == ["user", "assistant"]
        assert msgs[1].message_id == done["message_id"]


def test_stream_refusal_emits_no_tokens_and_never_calls_llm(stream_env) -> None:
    """When retrieval score is below threshold, emit sources then done(refused=true) with no LLM call."""
    client, state, _db_url = stream_env
    pdf_bytes = _make_pdf_bytes(["Annual leave policy: employees receive 20 days."])
    assert (
        client.post(
            "/documents",
            files={"file": ("Leave.pdf", pdf_bytes, "application/pdf")},
        ).status_code
        == 202
    )
    sid = client.post("/sessions").json()["session_id"]

    resp = client.post(
        "/ask/stream",
        json={"session_id": sid, "question": "What is the capital of France?"},
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    event_names = [name for name, _payload in events]
    assert event_names == ["sources", "done"]
    assert events[-1][1]["refused"] is True
    assert events[-1][1]["citations"] == []
    assert state["called"] is False


def test_stream_error_does_not_save_assistant_message(stream_env) -> None:
    """If streaming fails mid-stream, emit error event and save zero assistant messages."""
    client, state, db_url = stream_env
    state["raise_mid_stream"] = True

    pdf_bytes = _make_pdf_bytes(["Annual leave policy: employees receive 20 days."])
    assert (
        client.post(
            "/documents",
            files={"file": ("Leave.pdf", pdf_bytes, "application/pdf")},
        ).status_code
        == 202
    )
    sid = client.post("/sessions").json()["session_id"]

    resp = client.post(
        "/ask/stream",
        json={"session_id": sid, "question": "How many annual leave days?"},
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    assert events[0][0] == "sources"
    assert events[-1][0] == "error"
    assert "Traceback" not in events[-1][1]["detail"]

    with get_session(db_url) as session:
        assistant_count = session.scalar(
            select(func.count(Message.message_id)).where(
                Message.session_id == sid,
                Message.role == "assistant",
            )
        )
        assert assistant_count == 0
