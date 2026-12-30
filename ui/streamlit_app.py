"""Streamlit chat UI connected to the DocQA FastAPI backend."""

from __future__ import annotations

import json
import sys
import time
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


def _auth_headers(token: str | None) -> dict[str, str]:
    """Build Authorization Bearer header when a token is provided."""
    return {"Authorization": f"Bearer {token}"} if token else {}


def register_api(
    api_url: str,
    email: str,
    password: str,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Register a new user account via POST /auth/register."""
    base = api_url.rstrip("/")
    return dict(
        _request(
            "POST",
            f"{base}/auth/register",
            json={"email": email, "password": password},
            client=client,
        )
    )


def login_api(
    api_url: str,
    email: str,
    password: str,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Log in via POST /auth/login and return access_token and token_type."""
    base = api_url.rstrip("/")
    return dict(
        _request(
            "POST",
            f"{base}/auth/login",
            json={"email": email, "password": password},
            client=client,
        )
    )


def fetch_job_status_api(
    api_url: str,
    job_id: str,
    token: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Poll background indexing status from GET /jobs/{job_id}."""
    base = api_url.rstrip("/")
    return dict(
        _request(
            "GET",
            f"{base}/jobs/{job_id}",
            headers=_auth_headers(token),
            client=client,
        )
    )


def fetch_documents(
    api_url: str,
    token: str | None = None,
    client: httpx.Client | None = None,
) -> list[dict[str, Any]]:
    """Fetch indexed documents from GET /documents."""
    base = api_url.rstrip("/")
    return list(
        _request(
            "GET",
            f"{base}/documents",
            headers=_auth_headers(token),
            client=client,
        )
    )


def upload_pdf(
    api_url: str,
    file_name: str,
    file_bytes: bytes,
    token: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Upload a PDF to POST /documents."""
    base = api_url.rstrip("/")
    files = {"file": (file_name, file_bytes, "application/pdf")}
    return dict(
        _request(
            "POST",
            f"{base}/documents",
            files=files,
            headers=_auth_headers(token),
            client=client,
        )
    )


def delete_document_api(
    api_url: str,
    doc_id: str,
    token: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Delete a document via DELETE /documents/{doc_id}."""
    base = api_url.rstrip("/")
    return dict(
        _request(
            "DELETE",
            f"{base}/documents/{doc_id}",
            headers=_auth_headers(token),
            client=client,
        )
    )


def create_session_api(
    api_url: str,
    token: str | None = None,
    client: httpx.Client | None = None,
) -> str:
    """Create a new chat session via POST /sessions and return session_id."""
    base = api_url.rstrip("/")
    data = dict(
        _request(
            "POST",
            f"{base}/sessions",
            headers=_auth_headers(token),
            client=client,
        )
    )
    return str(data["session_id"])


def ask_question_api(
    api_url: str,
    session_id: str,
    question: str,
    file_name: str | None = None,
    token: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Send a question to POST /ask and return answer, citations, and sources."""
    base = api_url.rstrip("/")
    payload: dict[str, Any] = {"session_id": session_id, "question": question}
    if file_name:
        payload["file_name"] = file_name
    return dict(
        _request(
            "POST",
            f"{base}/ask",
            json=payload,
            headers=_auth_headers(token),
            client=client,
        )
    )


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
    token: str | None = None,
    client: httpx.Client | None = None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Stream SSE events from POST /ask/stream yielding (event_name, payload)."""
    base = api_url.rstrip("/")
    payload: dict[str, Any] = {"session_id": session_id, "question": question}
    if file_name:
        payload["file_name"] = file_name
    headers = _auth_headers(token)

    try:
        if client is not None:
            with client.stream(
                "POST", f"{base}/ask/stream", json=payload, headers=headers
            ) as response:
                response.raise_for_status()
                yield from _iter_sse_events(response)
        else:
            with (
                httpx.Client(timeout=120.0) as managed_client,
                managed_client.stream(
                    "POST", f"{base}/ask/stream", json=payload, headers=headers
                ) as response,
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
    token: str | None = None,
    client: httpx.Client | None = None,
) -> tuple[bytes, str | None]:
    """Fetch a highlighted citation page PNG from GET /citations/{chunk_id}/image."""
    base = api_url.rstrip("/")
    url = f"{base}/citations/{chunk_id}/image"
    headers = _auth_headers(token)
    try:
        if client is not None:
            response = client.get(url, headers=headers)
        else:
            with httpx.Client(timeout=60.0) as managed_client:
                response = managed_client.get(url, headers=headers)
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
    token: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Submit thumbs up/down/none feedback via POST /messages/{message_id}/feedback."""
    base = api_url.rstrip("/")
    return dict(
        _request(
            "POST",
            f"{base}/messages/{message_id}/feedback",
            json={"feedback": feedback},
            headers=_auth_headers(token),
            client=client,
        )
    )


def generate_questions_api(
    api_url: str,
    doc_id: str,
    *,
    count: int = 10,
    difficulty: str = "medium",
    language: str = "en",
    page_start: int | None = None,
    page_end: int | None = None,
    token: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Generate study questions via POST /documents/{doc_id}/questions."""
    base = api_url.rstrip("/")
    payload: dict[str, Any] = {
        "count": count,
        "difficulty": difficulty,
        "language": language,
    }
    if page_start is not None:
        payload["page_start"] = page_start
    if page_end is not None:
        payload["page_end"] = page_end
    return dict(
        _request(
            "POST",
            f"{base}/documents/{doc_id}/questions",
            json=payload,
            headers=_auth_headers(token),
            timeout=120.0,
            client=client,
        )
    )


def fetch_question_sets_api(
    api_url: str,
    doc_id: str,
    token: str | None = None,
    client: httpx.Client | None = None,
) -> list[dict[str, Any]]:
    """Fetch saved question sets via GET /documents/{doc_id}/question-sets."""
    base = api_url.rstrip("/")
    return list(
        _request(
            "GET",
            f"{base}/documents/{doc_id}/question-sets",
            headers=_auth_headers(token),
            client=client,
        )
    )


def fetch_question_set_api(
    api_url: str,
    set_id: str,
    token: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Fetch all questions in a saved set via GET /question-sets/{set_id}."""
    base = api_url.rstrip("/")
    return dict(
        _request(
            "GET",
            f"{base}/question-sets/{set_id}",
            headers=_auth_headers(token),
            client=client,
        )
    )


def fetch_document_evaluation_api(
    api_url: str,
    doc_id: str,
    token: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Fetch processing trace, page stats, and consistency from GET /documents/{doc_id}/evaluation."""
    base = api_url.rstrip("/")
    return dict(
        _request(
            "GET",
            f"{base}/documents/{doc_id}/evaluation",
            headers=_auth_headers(token),
            client=client,
        )
    )


def fetch_document_queries_api(
    api_url: str,
    doc_id: str,
    *,
    limit: int = 20,
    token: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Fetch recent query traces from GET /documents/{doc_id}/queries."""
    base = api_url.rstrip("/")
    return dict(
        _request(
            "GET",
            f"{base}/documents/{doc_id}/queries",
            params={"limit": limit},
            headers=_auth_headers(token),
            client=client,
        )
    )


def fetch_query_trace_api(
    api_url: str,
    trace_id: str,
    token: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Fetch one full query trace from GET /queries/{trace_id}."""
    base = api_url.rstrip("/")
    return dict(
        _request(
            "GET",
            f"{base}/queries/{trace_id}",
            headers=_auth_headers(token),
            client=client,
        )
    )


def format_questions_markdown(file_name: str, questions: list[dict[str, Any]]) -> str:
    """Format generated study questions as a downloadable Markdown document."""
    lines = [f"# Study Questions — {file_name}", ""]
    for idx, q in enumerate(questions, start=1):
        lines.append(f"## {idx}. {q['question']}")
        lines.append(f"- **Difficulty:** {q.get('difficulty', 'medium')}")
        lines.append(f"- **Answer:** {q['answer']}")
        lines.append(f"- **Citation:** {q.get('file_name', file_name)}, p. {q['cite_page']}")
        lines.append("")
    return "\n".join(lines)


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


def _init_session_state(api_url: str, token: str) -> None:
    """Initialize Streamlit session_state keys and ensure a chat session exists."""
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("is_loading", False)
    st.session_state.setdefault("confirm_delete_doc_id", None)
    st.session_state.setdefault("feedback_by_message", {})
    st.session_state.setdefault("citation_preview_by_msg", {})
    if "session_id" not in st.session_state or not st.session_state["session_id"]:
        try:
            st.session_state["session_id"] = create_session_api(api_url, token=token)
        except ApiClientError as exc:
            st.session_state["session_id"] = ""
            st.error(str(exc))


def _render_auth_screen(api_url: str) -> None:
    """Render Sign in / Create account tabs when the user is not authenticated."""
    st.info("Sign in or create an account to manage your private PDFs and chats.")
    tab_login, tab_register = st.tabs(["Sign in", "Create account"])

    with tab_login:
        with st.form("login_form"):
            email = st.text_input("Email", key="login_email")
            password = st.text_input("Password", type="password", key="login_password")
            submitted = st.form_submit_button("Sign in", use_container_width=True)
        if submitted:
            try:
                data = login_api(api_url, email, password)
                st.session_state["access_token"] = str(data["access_token"])
                st.session_state["user_email"] = email.strip().lower()
                st.session_state["session_id"] = ""
                st.session_state["messages"] = []
                st.session_state["citation_preview_by_msg"] = {}
                st.rerun()
            except ApiClientError as exc:
                st.error(str(exc))

    with tab_register:
        with st.form("register_form"):
            reg_email = st.text_input("Email", key="reg_email")
            reg_password = st.text_input(
                "Password (min 8 characters)", type="password", key="reg_password"
            )
            reg_submitted = st.form_submit_button("Create account", use_container_width=True)
        if reg_submitted:
            try:
                register_api(api_url, reg_email, reg_password)
                data = login_api(api_url, reg_email, reg_password)
                st.session_state["access_token"] = str(data["access_token"])
                st.session_state["user_email"] = reg_email.strip().lower()
                st.session_state["session_id"] = ""
                st.session_state["messages"] = []
                st.session_state["citation_preview_by_msg"] = {}
                st.success("Account created and signed in.")
                st.rerun()
            except ApiClientError as exc:
                st.error(str(exc))


def _render_sidebar(api_url: str, token: str) -> list[dict[str, Any]]:
    """Render sidebar account info, upload, documents list, new chat, and settings."""
    settings = get_settings()
    with st.sidebar:
        st.header("DocQA")
        if st.session_state.get("user_email"):
            st.caption(f"Signed in as `{st.session_state['user_email']}`")
        if st.button("Sign out", use_container_width=True):
            for key in (
                "access_token",
                "user_email",
                "session_id",
                "messages",
                "citation_preview_by_msg",
                "feedback_by_message",
                "confirm_delete_doc_id",
            ):
                st.session_state.pop(key, None)
            st.rerun()

        if st.button("New chat", use_container_width=True):
            try:
                st.session_state["session_id"] = create_session_api(api_url, token=token)
                st.session_state["messages"] = []
                st.session_state["citation_preview_by_msg"] = {}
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
                        token=token,
                    )
                    if result.get("duplicate"):
                        st.info(f"Duplicate file: using existing {result['file_name']}.")
                    elif result.get("job_id"):
                        job_id = str(result["job_id"])
                        final_status = "queued"
                        final_error = None
                        for _ in range(90):
                            job = fetch_job_status_api(api_url, job_id, token=token)
                            final_status = str(job.get("status", "queued"))
                            final_error = job.get("error")
                            if final_status in ("finished", "failed"):
                                break
                            time.sleep(0.5)
                        if final_status == "finished":
                            st.success(f"Indexed {uploaded_file.name}.")
                        elif final_status == "failed":
                            st.error(f"Indexing failed: {final_error or 'Unknown error.'}")
                        else:
                            st.info("Indexing is still running in the background.")
                    else:
                        st.success(f"Indexed {result['file_name']} ({result.get('page_count', 0)} pages).")
                except ApiClientError as exc:
                    st.error(str(exc))

        st.subheader("Documents")
        documents: list[dict[str, Any]] = []
        try:
            documents = fetch_documents(api_url, token=token)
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
                                delete_document_api(api_url, doc_id, token=token)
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
            st.text_input("Retrieval mode", value=str(settings.retrieval_mode), disabled=True)

    return documents


def _render_assistant_extras(
    api_url: str,
    token: str,
    msg: dict[str, Any],
    index: int,
) -> None:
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
                                api_url, str(chunk_id), token=token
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
                    submit_feedback_api(api_url, message_id, "up", token=token)
                    st.session_state["feedback_by_message"][message_id] = "up"
                except ApiClientError as exc:
                    st.error(str(exc))
        with c_down:
            if st.button("👎", key=f"down_{message_id}_{index}"):
                try:
                    submit_feedback_api(api_url, message_id, "down", token=token)
                    st.session_state["feedback_by_message"][message_id] = "down"
                except ApiClientError as exc:
                    st.error(str(exc))
        if current_fb in ("up", "down"):
            st.caption(f"Feedback recorded: {current_fb}")


def _render_study_view(api_url: str, token: str, documents: list[dict[str, Any]]) -> None:
    """Render study question generator, saved sets, and Markdown export."""
    ready_docs = [
        doc for doc in documents if str(doc.get("status", "")).lower() == "ready"
    ]
    if not ready_docs:
        st.info("Upload and finish indexing a PDF in the sidebar first to generate study questions.")
        return

    doc_labels = {str(d["doc_id"]): f"{d['file_name']} ({d['page_count']} pages)" for d in ready_docs}
    selected_doc_id = st.selectbox(
        "Document",
        options=list(doc_labels.keys()),
        format_func=lambda did: doc_labels[did],
        key="study_doc_id",
    )
    selected_doc = next(d for d in ready_docs if str(d["doc_id"]) == selected_doc_id)
    max_pages = max(1, int(selected_doc.get("page_count") or 1))

    c1, c2, c3 = st.columns(3)
    with c1:
        count = int(st.number_input("Questions", min_value=1, max_value=30, value=10, step=1))
    with c2:
        difficulty = st.selectbox("Difficulty", options=["easy", "medium", "hard"], index=1)
    with c3:
        language = st.selectbox("Language", options=["en", "ta"], index=0)

    use_range = st.checkbox("Restrict to page range", value=False)
    page_start: int | None = None
    page_end: int | None = None
    if use_range:
        r1, r2 = st.columns(2)
        with r1:
            page_start = int(
                st.number_input("Start page", min_value=1, max_value=max_pages, value=1, step=1)
            )
        with r2:
            page_end = int(
                st.number_input(
                    "End page", min_value=1, max_value=max_pages, value=max_pages, step=1
                )
            )

    if st.button("Generate study questions", type="primary"):
        with st.spinner("Generating and verifying study questions..."):
            try:
                generated = generate_questions_api(
                    api_url,
                    selected_doc_id,
                    count=count,
                    difficulty=difficulty,
                    language=language,
                    page_start=page_start,
                    page_end=page_end,
                    token=token,
                )
                st.session_state["active_study_set"] = {
                    "set_id": generated.get("set_id"),
                    "file_name": selected_doc["file_name"],
                    "questions": generated.get("questions", []),
                    "dropped_count": int(generated.get("dropped_count", 0)),
                }
                if generated.get("dropped_count"):
                    st.caption(
                        f"Dropped {generated['dropped_count']} unverified question(s) during citation check."
                    )
            except ApiClientError as exc:
                st.error(str(exc))

    active_set = st.session_state.get("active_study_set")
    if active_set and active_set.get("questions"):
        questions = active_set["questions"]
        st.subheader(f"Study Set ({len(questions)} questions)")
        md_content = format_questions_markdown(str(active_set["file_name"]), questions)
        st.download_button(
            "Download as Markdown",
            data=md_content,
            file_name=f"study_questions_{Path(str(active_set['file_name'])).stem}.md",
            mime="text/markdown",
        )
        for idx, q in enumerate(questions, start=1):
            st.markdown(f"**{idx}. {q['question']}**")
            with st.expander(f"Show answer & citation (#{idx})"):
                st.write(q["answer"])
                st.caption(f"Citation: `{q.get('file_name', active_set['file_name'])}, p. {q['cite_page']}`")

    with st.expander("Previous question sets"):
        try:
            sets = fetch_question_sets_api(api_url, selected_doc_id, token=token)
        except ApiClientError as exc:
            st.error(str(exc))
            sets = []
        if not sets:
            st.caption("No previous sets saved for this document yet.")
        else:
            for item in sets:
                sid = str(item["set_id"])
                label = (
                    f"{item['question_count']} Qs · {item['difficulty']} · {item['language']} "
                    f"(pages {item['page_start']}-{item['page_end']})"
                )
                if st.button(f"Load: {label}", key=f"load_qset_{sid}"):
                    try:
                        loaded = fetch_question_set_api(api_url, sid, token=token)
                        st.session_state["active_study_set"] = {
                            "set_id": loaded["set_id"],
                            "file_name": loaded["file_name"],
                            "questions": loaded.get("questions", []),
                            "dropped_count": 0,
                        }
                        st.rerun()
                    except ApiClientError as exc:
                        st.error(str(exc))


def _render_evaluation_view(
    api_url: str,
    token: str,
    documents: list[dict[str, Any]],
) -> None:
    """Render per-document ingestion timeline, pages table, consistency check, and query traces."""
    import pandas as pd

    if not documents:
        st.info("Upload a PDF in the sidebar first to inspect its processing trace.")
        return

    doc_labels = {
        str(d["doc_id"]): f"{d['file_name']} ({d['status']})" for d in documents
    }
    selected_doc_id = st.selectbox(
        "Document",
        options=list(doc_labels.keys()),
        format_func=lambda did: doc_labels[did],
        key="eval_doc_id",
    )

    try:
        eval_data = fetch_document_evaluation_api(api_url, selected_doc_id, token=token)
        queries_data = fetch_document_queries_api(api_url, selected_doc_id, limit=20, token=token)
    except ApiClientError as exc:
        st.error(str(exc))
        return

    totals = eval_data.get("totals") or queries_data.get("totals") or {}
    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Total cost", f"${float(totals.get('total_cost_usd', 0.0)):.6f}")
    with m2:
        st.metric("Total queries", int(totals.get("total_queries", 0)))
    with m3:
        st.metric("Avg latency", f"{float(totals.get('avg_latency_ms', 0.0)):.0f} ms")

    consistency = eval_data.get("consistency") or {}
    chroma_n = int(consistency.get("chroma", 0))
    sqlite_n = int(consistency.get("sqlite", 0))
    if consistency.get("match"):
        st.success(f"Consistency check passed: Chroma ({chroma_n}) == SQLite ({sqlite_n}) chunks.")
    else:
        st.warning(
            f"Consistency mismatch detected: Chroma has {chroma_n} chunks vs SQLite has {sqlite_n} chunks."
        )

    st.subheader("Ingestion Stage Timeline")
    status_icons = {
        "ok": "🟢",
        "skipped": "⚪",
        "warning": "🟡",
        "failed": "🔴",
    }
    stages = eval_data.get("stages") or []
    if not stages:
        st.caption("No ingestion trace events recorded for this document.")
    else:
        for ev in stages:
            icon = status_icons.get(str(ev.get("status", "")).lower(), "⚪")
            stage_name = str(ev.get("stage", "")).upper()
            duration = int(ev.get("duration_ms", 0))
            detail_str = ", ".join(
                f"{k}={v}" for k, v in (ev.get("detail") or {}).items()
            )
            st.markdown(f"{icon} **{stage_name}** (`{ev.get('status')}`, {duration} ms) — {detail_str}")

    st.subheader("Pages")
    pages = eval_data.get("pages") or []
    if not pages:
        st.caption("No page rows recorded.")
    else:
        pages_df = pd.DataFrame(
            [
                {
                    "page": p["page_number"],
                    "chars": p["char_count"],
                    "ocr_used": p["ocr_used"],
                    "confidence": p["ocr_confidence"],
                    "chunks": p["chunk_count"],
                    "low_confidence": p.get("low_confidence", False),
                }
                for p in pages
            ]
        )

        def _highlight_low_conf(row: Any) -> list[str]:
            color = "background-color: #FEF6E6" if row.get("low_confidence") else ""
            return [color] * len(row)

        st.dataframe(
            pages_df.style.apply(_highlight_low_conf, axis=1),
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Query Trace")
    traces = queries_data.get("traces") or []
    if not traces:
        st.caption("No queries recorded for this document yet.")
    else:
        trace_df = pd.DataFrame(
            [
                {
                    "time": str(t.get("created_at", ""))[:19].replace("T", " "),
                    "question": t.get("question", ""),
                    "route": t.get("route_used", ""),
                    "refused": t.get("refused", False),
                    "refusal_reason": t.get("refusal_reason") or "",
                    "top_score": t.get("top_score"),
                    "latency_ms": t.get("latency_ms", 0),
                    "cost_usd": round(float(t.get("cost_usd", 0.0)), 6),
                }
                for t in traces
            ]
        )
        st.dataframe(trace_df, use_container_width=True, hide_index=True)

        trace_labels = {
            str(t["trace_id"]): f"{str(t.get('created_at', ''))[:19]} | {str(t.get('question', ''))[:60]}"
            for t in traces
        }
        chosen_trace_id = st.selectbox(
            "Inspect query trace hits",
            options=list(trace_labels.keys()),
            format_func=lambda tid: trace_labels[tid],
            key="eval_trace_id",
        )
        try:
            full_trace = fetch_query_trace_api(api_url, chosen_trace_id, token=token)
            hits = full_trace.get("retrieval") or []
            if not hits:
                st.caption("No retrieved hits recorded for this query.")
            else:
                for idx, h in enumerate(hits, start=1):
                    st.markdown(
                        f"**#{idx} {h.get('file_name')} p.{h.get('page_number')}** — "
                        f"score: `{h.get('score')}` | vector: `{h.get('vector_score')}` | "
                        f"bm25: `{h.get('bm25_score')}` | rerank: `{h.get('rerank_score')}`"
                    )
                    st.caption(str(h.get("text", "")))
        except ApiClientError as exc:
            st.error(str(exc))


def main() -> None:
    """Run the Streamlit DocQA application."""
    st.set_page_config(page_title="DocQA - Document Q&A with Citations")
    st.title("DocQA - Document Q&A with Citations")

    settings = get_settings()
    api_url = settings.api_url

    token = st.session_state.get("access_token")
    if not token:
        _render_auth_screen(api_url)
        return

    _init_session_state(api_url, token)
    documents = _render_sidebar(api_url, token)

    mode = st.radio(
        "Workspace",
        options=["Chat", "Study", "Evaluation"],
        horizontal=True,
        label_visibility="collapsed",
    )
    if mode == "Study":
        _render_study_view(api_url, token, documents)
        return
    if mode == "Evaluation":
        _render_evaluation_view(api_url, token, documents)
        return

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
                _render_assistant_extras(api_url, token, msg, idx)

    prompt = st.chat_input(
        "Ask a question about your documents...",
        disabled=bool(st.session_state.get("is_loading", False)),
    )
    if prompt:
        session_id = st.session_state.get("session_id", "")
        if not session_id:
            try:
                session_id = create_session_api(api_url, token=token)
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
                token=token,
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
