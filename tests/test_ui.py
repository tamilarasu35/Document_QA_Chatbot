"""Tests for Phase 6 Streamlit UI client helpers and AppTest smoke rendering."""

import json

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from app.config import get_settings
from ui.streamlit_app import (
    ApiClientError,
    ask_question_api,
    create_session_api,
    delete_document_api,
    fetch_documents,
    format_status_chip,
    submit_feedback_api,
    upload_pdf,
)


def _mock_client(handler) -> httpx.Client:
    """Create an httpx.Client backed by an in-memory MockTransport."""
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_api_url_defaults_from_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """API_URL defaults to http://localhost:8000 and respects env override."""
    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    monkeypatch.delenv("API_URL", raising=False)
    assert get_settings().api_url == "http://localhost:8000"

    monkeypatch.setenv("API_URL", "http://127.0.0.1:9000")
    assert get_settings().api_url == "http://127.0.0.1:9000"


def test_ui_api_helpers_round_trip_with_mock_transport() -> None:
    """Verify UI API helpers call the expected FastAPI endpoints without network access."""
    seen: list[tuple[str, str]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        if request.method == "POST" and request.url.path == "/sessions":
            return httpx.Response(200, json={"session_id": "sess-1"})
        if request.method == "POST" and request.url.path == "/documents":
            return httpx.Response(
                200,
                json={
                    "doc_id": "doc-1",
                    "file_name": "Leave.pdf",
                    "page_count": 3,
                    "status": "ready",
                    "duplicate": False,
                },
            )
        if request.method == "GET" and request.url.path == "/documents":
            return httpx.Response(
                200,
                json=[
                    {
                        "doc_id": "doc-1",
                        "file_name": "Leave.pdf",
                        "status": "ready",
                        "page_count": 3,
                        "chunk_count": 4,
                    }
                ],
            )
        if request.method == "POST" and request.url.path == "/ask":
            body = json.loads(request.content.decode("utf-8"))
            assert body["session_id"] == "sess-1"
            assert body["file_name"] == "Leave.pdf"
            return httpx.Response(
                200,
                json={
                    "message_id": "msg-1",
                    "answer": "20 days [S1].",
                    "refused": False,
                    "citations": [{"file_name": "Leave.pdf", "page_number": 1}],
                    "sources": [
                        {
                            "rank": 1,
                            "file_name": "Leave.pdf",
                            "page_number": 1,
                            "score": 0.91,
                            "text": "20 days annual leave.",
                        }
                    ],
                },
            )
        if request.method == "POST" and request.url.path == "/messages/msg-1/feedback":
            return httpx.Response(200, json={"message_id": "msg-1", "feedback": "up"})
        if request.method == "DELETE" and request.url.path == "/documents/doc-1":
            return httpx.Response(200, json={"deleted": True, "doc_id": "doc-1"})
        return httpx.Response(404, json={"detail": "Not found"})

    with _mock_client(_handler) as client:
        sid = create_session_api("http://localhost:8000", client=client)
        assert sid == "sess-1"

        up = upload_pdf("http://localhost:8000", "Leave.pdf", b"%PDF-1.4", client=client)
        assert up["status"] == "ready"

        docs = fetch_documents("http://localhost:8000", client=client)
        assert len(docs) == 1

        ans = ask_question_api(
            "http://localhost:8000",
            sid,
            "How many days?",
            file_name="Leave.pdf",
            client=client,
        )
        assert ans["citations"] == [{"file_name": "Leave.pdf", "page_number": 1}]

        fb = submit_feedback_api("http://localhost:8000", "msg-1", "up", client=client)
        assert fb["feedback"] == "up"

        deleted = delete_document_api("http://localhost:8000", "doc-1", client=client)
        assert deleted["deleted"] is True

    assert seen == [
        ("POST", "/sessions"),
        ("POST", "/documents"),
        ("GET", "/documents"),
        ("POST", "/ask"),
        ("POST", "/messages/msg-1/feedback"),
        ("DELETE", "/documents/doc-1"),
    ]


def test_ui_api_helper_raises_safe_error_on_http_failure() -> None:
    """HTTP error responses surface detail via ApiClientError."""

    def _error_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"detail": "Uploaded file is not a valid PDF."})

    with (
        _mock_client(_error_handler) as client,
        pytest.raises(ApiClientError, match="Uploaded file is not a valid PDF."),
    ):
        upload_pdf("http://localhost:8000", "bad.pdf", b"not-a-pdf", client=client)


def test_format_status_chip() -> None:
    """Status chips render distinct labels for ready, processing, and failed."""
    assert "ready" in format_status_chip("ready")
    assert "processing" in format_status_chip("processing")
    assert "failed" in format_status_chip("failed")


def test_streamlit_app_renders_with_mocked_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """AppTest renders sidebar, document filter, and cited answers without network calls."""
    import ui.streamlit_app as app_module

    monkeypatch.setattr(app_module, "create_session_api", lambda _url, token=None: "sess-test")
    monkeypatch.setattr(
        app_module,
        "fetch_documents",
        lambda _url, token=None: [
            {
                "doc_id": "d1",
                "file_name": "Leave_Policy.pdf",
                "status": "ready",
                "page_count": 5,
                "chunk_count": 8,
            }
        ],
    )
    def _fake_stream(_url, session_id, question, file_name=None, token=None):
        yield (
            "sources",
            {
                "sources": [
                    {
                        "rank": 1,
                        "chunk_id": "Leave_Policy.pdf_p2_c0",
                        "file_name": "Leave_Policy.pdf",
                        "page_number": 2,
                        "score": 0.92,
                        "text": "Employees receive 20 days of annual leave.",
                    }
                ]
            },
        )
        yield ("token", {"text": "Annual leave "})
        yield ("token", {"text": "is 20 days [S1]."})
        yield (
            "done",
            {
                "message_id": "m1",
                "refused": False,
                "citations": [
                    {
                        "chunk_id": "Leave_Policy.pdf_p2_c0",
                        "file_name": "Leave_Policy.pdf",
                        "page_number": 2,
                    }
                ],
                "latency_ms": 120,
                "cost_usd": 0.0005,
            },
        )

    monkeypatch.setattr(app_module, "stream_ask_api", _fake_stream)

    def _run_app() -> None:
        from ui.streamlit_app import main

        main()

    at = AppTest.from_function(_run_app, default_timeout=15)
    at.session_state["access_token"] = "test-bearer-token"
    at.session_state["user_email"] = "tester@example.com"
    at.run()
    assert not at.exception
    assert at.session_state["session_id"] == "sess-test"
    assert len(at.selectbox) == 1
    assert at.selectbox[0].options == ["All documents", "Leave_Policy.pdf"]

    at.chat_input[0].set_value("How many annual leave days?").run()
    assert not at.exception
    assert len(at.session_state["messages"]) == 2
    assert "Leave_Policy.pdf, p. 2" in " ".join(m.value for m in at.markdown)
