"""Streamlit chat UI connected to the DocQA FastAPI backend."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings


class ApiClientError(Exception):
    """Safe user-facing error raised when calling the DocQA FastAPI backend."""


def _extract_error_detail(response: httpx.Response) -> str:
    """Extract a clean error message from a FastAPI error response."""
    try:
        payload = response.json()
        if isinstance(payload, dict) and "detail" in payload:
            return str(payload["detail"])
    except (ValueError, KeyError, TypeError):
        return f"Request failed with status {response.status_code}."
    return f"Request failed with status {response.status_code}."


def _request(
    method: str,
    url: str,
    *,
    client: httpx.Client | None = None,
    timeout: float = 60.0,
    **kwargs: Any,
) -> Any:
    """Execute an HTTP request against the FastAPI backend with safe error wrapping."""
    try:
        if client is not None:
            response = client.request(method, url, **kwargs)
        else:
            with httpx.Client(timeout=timeout) as managed_client:
                response = managed_client.request(method, url, **kwargs)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        raise ApiClientError(_extract_error_detail(exc.response)) from exc
    except httpx.RequestError as exc:
        raise ApiClientError(f"Could not reach API server: {exc}") from exc


def fetch_documents(
    api_url: str,
    client: httpx.Client | None = None,
) -> list[dict[str, Any]]:
    """Fetch indexed documents from GET /documents."""
    base = api_url.rstrip("/")
    return list(_request("GET", f"{base}/documents", client=client))


def upload_pdf(
    api_url: str,
    file_name: str,
    file_bytes: bytes,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Upload a PDF to POST /documents."""
    base = api_url.rstrip("/")
    files = {"file": (file_name, file_bytes, "application/pdf")}
    return dict(_request("POST", f"{base}/documents", files=files, client=client))


def delete_document_api(
    api_url: str,
    doc_id: str,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Delete a document via DELETE /documents/{doc_id}."""
    base = api_url.rstrip("/")
    return dict(_request("DELETE", f"{base}/documents/{doc_id}", client=client))


def create_session_api(
    api_url: str,
    client: httpx.Client | None = None,
) -> str:
    """Create a new chat session via POST /sessions and return session_id."""
    base = api_url.rstrip("/")
    data = dict(_request("POST", f"{base}/sessions", client=client))
    return str(data["session_id"])


def ask_question_api(
    api_url: str,
    session_id: str,
    question: str,
    file_name: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Send a question to POST /ask and return answer, citations, and sources."""
    base = api_url.rstrip("/")
    payload: dict[str, Any] = {"session_id": session_id, "question": question}
    if file_name:
        payload["file_name"] = file_name
    return dict(_request("POST", f"{base}/ask", json=payload, client=client))


def _iter_sse_events(response: httpx.Response) -> Iterator[tuple[str, dict[str, Any]]]:
    """Parse SSE event/data frames from a streaming httpx response."""
    event_name = "message"
    data_lines: list[str] = []
    for line in response.iter_lines():
        if line == "":
            if data_lines:
                raw_data = "\n".join(data_lines)
                try:
                    parsed = json.loads(raw_data)
                except ValueError:
                    parsed = {"text": raw_data}
                yield (event_name, parsed if isinstance(parsed, dict) else {"value": parsed})
            event_name = "message"
            data_lines = []
        elif line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].strip())
    if data_lines:
        raw_data = "\n".join(data_lines)
        try:
            parsed = json.loads(raw_data)
        except ValueError:
            parsed = {"text": raw_data}
        yield (event_name, parsed if isinstance(parsed, dict) else {"value": parsed})


def stream_ask_api(
    api_url: str,
    session_id: str,
    question: str,
    file_name: str | None = None,
    client: httpx.Client | None = None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Stream SSE events from POST /ask/stream yielding (event_name, payload)."""
    base = api_url.rstrip("/")
    payload: dict[str, Any] = {"session_id": session_id, "question": question}
    if file_name:
        payload["file_name"] = file_name

    try:
        if client is not None:
            with client.stream("POST", f"{base}/ask/stream", json=payload) as response:
                response.raise_for_status()
                yield from _iter_sse_events(response)
        else:
            with (
                httpx.Client(timeout=120.0) as managed_client,
                managed_client.stream("POST", f"{base}/ask/stream", json=payload) as response,
            ):
                response.raise_for_status()
                yield from _iter_sse_events(response)
    except httpx.HTTPStatusError as exc:
        raise ApiClientError(_extract_error_detail(exc.response)) from exc
    except httpx.RequestError as exc:
        raise ApiClientError(f"Could not reach API server: {exc}") from exc


def fetch_citation_image_api(
    api_url: str,
    chunk_id: str,
    client: httpx.Client | None = None,
) -> tuple[bytes, str | None]:
    """Fetch a highlighted citation page PNG from GET /citations/{chunk_id}/image."""
    base = api_url.rstrip("/")
    url = f"{base}/citations/{chunk_id}/image"
    try:
        if client is not None:
            response = client.get(url)
        else:
            with httpx.Client(timeout=60.0) as managed_client:
                response = managed_client.get(url)
        response.raise_for_status()
        return response.content, response.headers.get("X-Highlight")
    except httpx.HTTPStatusError as exc:
        raise ApiClientError(_extract_error_detail(exc.response)) from exc
    except httpx.RequestError as exc:
        raise ApiClientError(f"Could not reach API server: {exc}") from exc


def submit_feedback_api(
    api_url: str,
    message_id: str,
    feedback: str,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Submit thumbs up/down/none feedback via POST /messages/{message_id}/feedback."""
    base = api_url.rstrip("/")
    return dict(
        _request(
            "POST",
            f"{base}/messages/{message_id}/feedback",
            json={"feedback": feedback},
            client=client,
        )
    )


def format_status_chip(status: str) -> str:
    """Format document status as a readable status chip label."""
    normalized = status.strip().lower()
    if normalized == "ready":
        return "🟢 ready"
    if normalized == "processing":
        return "🟡 processing"
    if normalized == "failed":
        return "🔴 failed"
    return normalized


def _init_session_state(api_url: str) -> None:
    """Initialize Streamlit session_state keys and ensure a chat session exists."""
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("is_loading", False)
    st.session_state.setdefault("confirm_delete_doc_id", None)
    st.session_state.setdefault("feedback_by_message", {})
    st.session_state.setdefault("citation_preview_by_msg", {})
    if "session_id" not in st.session_state or not st.session_state["session_id"]:
        try:
            st.session_state["session_id"] = create_session_api(api_url)
        except ApiClientError as exc:
            st.session_state["session_id"] = ""
            st.error(str(exc))


def _render_sidebar(api_url: str) -> list[dict[str, Any]]:
    """Render sidebar upload, documents list with delete confirmation, new chat, and settings."""
    settings = get_settings()
    with st.sidebar:
        st.header("DocQA")
        if st.button("New chat", use_container_width=True):
            try:
                st.session_state["session_id"] = create_session_api(api_url)
                st.session_state["messages"] = []
                st.session_state["confirm_delete_doc_id"] = None
                st.rerun()
            except ApiClientError as exc:
                st.error(str(exc))

        st.subheader("Upload PDF")
        uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])
        if uploaded_file is not None and st.button("Upload", use_container_width=True):
            with st.spinner("Uploading and indexing PDF..."):
                try:
                    result = upload_pdf(
                        api_url,
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                    )
                    if result.get("duplicate"):
                        st.info(f"Duplicate file: using existing {result['file_name']}.")
                    else:
                        st.success(f"Indexed {result['file_name']} ({result['page_count']} pages).")
                except ApiClientError as exc:
                    st.error(str(exc))

        st.subheader("Documents")
        documents: list[dict[str, Any]] = []
        try:
            documents = fetch_documents(api_url)
        except ApiClientError as exc:
            st.error(str(exc))

        if not documents:
            st.caption("No documents uploaded yet.")
        else:
            for doc in documents:
                doc_id = str(doc["doc_id"])
                col_info, col_del = st.columns([4, 2])
                with col_info:
                    st.write(f"**{doc['file_name']}**")
                    st.caption(
                        f"{format_status_chip(doc['status'])} | {doc['page_count']} pages"
                    )
                with col_del:
                    if st.button("Delete", key=f"del_{doc_id}"):
                        st.session_state["confirm_delete_doc_id"] = doc_id

                if st.session_state.get("confirm_delete_doc_id") == doc_id:
                    st.warning(f"Delete {doc['file_name']}?")
                    c_yes, c_no = st.columns(2)
                    with c_yes:
                        if st.button("Confirm", key=f"confirm_{doc_id}"):
                            try:
                                delete_document_api(api_url, doc_id)
                                st.session_state["confirm_delete_doc_id"] = None
                                st.rerun()
                            except ApiClientError as exc:
                                st.error(str(exc))
                    with c_no:
                        if st.button("Cancel", key=f"cancel_{doc_id}"):
                            st.session_state["confirm_delete_doc_id"] = None
                            st.rerun()

        with st.expander("Settings"):
            st.text_input("Top-k", value=str(settings.top_k), disabled=True)
            st.text_input("Score threshold", value=str(settings.score_threshold), disabled=True)

    return documents


def _render_assistant_extras(api_url: str, msg: dict[str, Any], index: int) -> None:
    """Render refusal warning or citations, expandable sources, and feedback buttons."""
    if msg.get("refused"):
        st.warning("I don't know. The documents don't contain enough evidence.")
    else:
        citations = msg.get("citations") or []
        if citations:
            st.markdown("**Citations:**")
            for c_idx, c in enumerate(citations):
                label = f"{c['file_name']}, p. {c['page_number']}"
                chunk_id = c.get("chunk_id")
                c_left, c_right = st.columns([4, 3])
                with c_left:
                    st.markdown(f"`{label}`")
                with c_right:
                    if chunk_id and st.button(
                        "View highlighted page",
                        key=f"cite_img_{index}_{c_idx}_{chunk_id}",
                    ):
                        try:
                            png_bytes, x_highlight = fetch_citation_image_api(
                                api_url, str(chunk_id)
                            )
                            st.session_state["citation_preview_by_msg"][index] = {
                                "label": label,
                                "bytes": png_bytes,
                                "highlight": x_highlight,
                            }
                        except ApiClientError as exc:
                            st.error(str(exc))

            preview = st.session_state.get("citation_preview_by_msg", {}).get(index)
            if preview:
                caption = f"{preview['label']}"
                if preview.get("highlight") == "approximate":
                    caption += " (approximate match — exact snippet not located)"
                elif preview.get("highlight") == "ocr":
                    caption += " (OCR page: highlight unavailable)"
                st.image(preview["bytes"], caption=caption, use_container_width=True)

    sources = msg.get("sources") or []
    with st.expander("Sources"):
        if not sources:
            st.caption("No retrieved sources.")
        else:
            for src in sources:
                st.markdown(
                    f"**#{src['rank']} {src['file_name']} (p. {src['page_number']})** "
                    f"— score: `{src['score']:.3f}`"
                )
                st.caption(src.get("text", ""))

    message_id = msg.get("message_id")
    if message_id:
        current_fb = st.session_state["feedback_by_message"].get(message_id, "none")
        c_up, c_down, _ = st.columns([1, 1, 8])
        with c_up:
            if st.button("👍", key=f"up_{message_id}_{index}"):
                try:
                    submit_feedback_api(api_url, message_id, "up")
                    st.session_state["feedback_by_message"][message_id] = "up"
                except ApiClientError as exc:
                    st.error(str(exc))
        with c_down:
            if st.button("👎", key=f"down_{message_id}_{index}"):
                try:
                    submit_feedback_api(api_url, message_id, "down")
                    st.session_state["feedback_by_message"][message_id] = "down"
                except ApiClientError as exc:
                    st.error(str(exc))
        if current_fb in ("up", "down"):
            st.caption(f"Feedback recorded: {current_fb}")


def main() -> None:
    """Run the Streamlit DocQA application."""
    st.set_page_config(page_title="DocQA - Document Q&A with Citations")
    st.title("DocQA - Document Q&A with Citations")

    settings = get_settings()
    api_url = settings.api_url

    _init_session_state(api_url)
    documents = _render_sidebar(api_url)

    ready_files = [
        str(doc["file_name"])
        for doc in documents
        if str(doc.get("status", "")).lower() == "ready"
    ]
    filter_options = ["All documents", *ready_files]
    selected_filter = st.selectbox("Filter by document", options=filter_options)
    selected_file = None if selected_filter == "All documents" else selected_filter

    for idx, msg in enumerate(st.session_state["messages"]):
        role = msg["role"]
        with st.chat_message(role):
            if role == "user":
                _left_col, right_col = st.columns([2, 3])
                with right_col:
                    st.markdown(msg["content"])
            else:
                if not msg.get("refused"):
                    st.markdown(msg["content"])
                _render_assistant_extras(api_url, msg, idx)

    prompt = st.chat_input(
        "Ask a question about your documents...",
        disabled=bool(st.session_state.get("is_loading", False)),
    )
    if prompt:
        session_id = st.session_state.get("session_id", "")
        if not session_id:
            try:
                session_id = create_session_api(api_url)
                st.session_state["session_id"] = session_id
            except ApiClientError as exc:
                st.error(str(exc))
                return

        st.session_state["messages"].append({"role": "user", "content": prompt})
        st.session_state["is_loading"] = True
        stream_state: dict[str, Any] = {
            "sources": [],
            "done": None,
            "error": None,
            "tokens": [],
        }

        def _token_generator() -> Iterator[str]:
            for event_name, payload in stream_ask_api(
                api_url,
                session_id=session_id,
                question=prompt,
                file_name=selected_file,
            ):
                if event_name == "sources":
                    stream_state["sources"] = payload.get("sources", [])
                elif event_name == "token":
                    delta = str(payload.get("text", ""))
                    if delta:
                        stream_state["tokens"].append(delta)
                        yield delta
                elif event_name == "done":
                    stream_state["done"] = payload
                elif event_name == "error":
                    stream_state["error"] = str(
                        payload.get("detail", "Streaming failed.")
                    )

        try:
            with st.chat_message("assistant"):
                streamed_text = st.write_stream(_token_generator())
            if stream_state["error"]:
                st.error(stream_state["error"])
            elif stream_state["done"] is not None:
                done_meta = stream_state["done"]
                final_answer = (
                    "I don't know"
                    if done_meta.get("refused")
                    else (
                        str(streamed_text)
                        if streamed_text
                        else "".join(stream_state["tokens"])
                    )
                )
                st.session_state["messages"].append(
                    {
                        "role": "assistant",
                        "message_id": done_meta["message_id"],
                        "content": final_answer,
                        "refused": bool(done_meta.get("refused")),
                        "citations": done_meta.get("citations", []),
                        "sources": stream_state["sources"],
                    }
                )
        except ApiClientError as exc:
            st.error(str(exc))
        finally:
            st.session_state["is_loading"] = False
        st.rerun()


if __name__ == "__main__":
    main()
