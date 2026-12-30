"""Comprehensive Phase 8 QA scenario tests (23 end-to-end and edge-case scenarios)."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import fakeredis
import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.db import Chunk, Document, Page, QueryLog, get_session, init_db
from app.main import _runtime_overrides, app
from app.vector_store import query as vector_query
from app.worker import configure_worker

TEST_JWT_SECRET = "scenarios-test-jwt-secret-key-32-chars-min"


def _make_pdf(page_texts: list[str], *, fontfile: str | None = None) -> bytes:
    """Create an in-memory PDF with one page per text entry."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            if fontfile:
                page.insert_font(fontname="customfont", fontfile=fontfile)
                page.insert_textbox(
                    pymupdf.Rect(72, 72, 520, 750),
                    text,
                    fontname="customfont",
                )
            else:
                page.insert_textbox(pymupdf.Rect(72, 72, 520, 750), text)
    data = doc.tobytes()
    doc.close()
    return data


def _semantic_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic semantic vector embedder covering HR, refund, remote, and Tamil topics."""
    vectors: list[list[float]] = []
    for text in texts:
        lower = text.lower()
        leave_score = float(
            sum(
                w in lower
                for w in ("leave", "vacation", "pto", "annual", "holidays", "time off", "days off")
            )
            + ("விடுமுறை" in text or "தமிழ்" in text)
        )
        refund_score = float(sum(w in lower for w in ("refund", "reimbursement", "receipt", "invoice")))
        remote_score = float(sum(w in lower for w in ("remote", "work from home", "wfh", "equipment")))
        base = 0.05 if (leave_score + refund_score + remote_score) > 0 else 1.0
        vectors.append([leave_score, refund_score, remote_score, base])
    return vectors


@pytest.fixture
def qa_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Configure isolated storage, deterministic embeddings, and controllable fake Claude."""
    db_url = f"sqlite:///{(tmp_path / 'qa.db').as_posix()}"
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
    monkeypatch.setenv("ANTHROPIC_API_KEY", "qa-anthropic-key")
    monkeypatch.setenv("OPENAI_API_KEY", "qa-openai-key")
    monkeypatch.setenv("SCORE_THRESHOLD", "0.35")

    state = {
        "reply": "Full-time employees receive 20 days of annual leave [S1].",
        "input_tokens": 500,
        "output_tokens": 50,
    }

    monkeypatch.setattr("app.embeddings.embed_texts", _semantic_embed)

    class _FakeMessages:
        def create(self, **kwargs) -> SimpleNamespace:
            return SimpleNamespace(
                content=[SimpleNamespace(text=state["reply"])],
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
            client.post("/auth/register", json={"email": "qa@example.com", "password": "password123"})
            token = client.post(
                "/auth/login", json={"email": "qa@example.com", "password": "password123"}
            ).json()["access_token"]
            client.headers.update({"Authorization": f"Bearer {token}"})
            yield client, state, db_url, chroma_dir
    finally:
        configure_worker(connection=None, is_async=None)
        _runtime_overrides.clear()


def _upload(client: TestClient, name: str, pdf_bytes: bytes):
    return client.post("/documents", files={"file": (name, pdf_bytes, "application/pdf")})


def test_single_and_multi_doc_citations_and_filter(qa_env) -> None:
    """Scenarios 1-3: single doc citation, two-doc combined citation, and file_name filter."""
    client, state, _db_url, _chroma = qa_env

    leave_pdf = _make_pdf(["Annual leave policy: employees receive 20 days paid vacation per year."])
    remote_pdf = _make_pdf(
        [
            "Company overview page.",
            "Remote work policy: employees may work from home up to 3 days per week.",
        ]
    )
    assert _upload(client, "Leave.pdf", leave_pdf).status_code == 202
    assert _upload(client, "Remote.pdf", remote_pdf).status_code == 202

    sid = client.post("/sessions").json()["session_id"]

    # 1. Single document answer
    state["reply"] = "Employees get 20 days of annual leave [S1]."
    r1 = client.post("/ask", json={"session_id": sid, "question": "How many annual leave days?"})
    assert r1.status_code == 200
    assert r1.json()["refused"] is False
    assert r1.json()["citations"] == [{"file_name": "Leave.pdf", "page_number": 1}]

    # 2. Question needing two documents -> citations from both
    state["reply"] = "You get 20 annual leave days [S1] and can work remotely 3 days [S2]."
    r2 = client.post(
        "/ask",
        json={"session_id": sid, "question": "What are the annual leave and remote work rules?"},
    )
    assert r2.status_code == 200
    cited_files = {c["file_name"] for c in r2.json()["citations"]}
    assert cited_files == {"Leave.pdf", "Remote.pdf"}

    # 3. Document filter -> only Remote.pdf citations appear
    state["reply"] = "Remote work is allowed 3 days per week [S1]."
    r3 = client.post(
        "/ask",
        json={
            "session_id": sid,
            "question": "What are the remote work and leave rules?",
            "file_name": "Remote.pdf",
        },
    )
    assert r3.status_code == 200
    assert all(s["file_name"] == "Remote.pdf" for s in r3.json()["sources"])
    assert all(c["file_name"] == "Remote.pdf" for c in r3.json()["citations"])


def test_refusals_and_reworded_question(qa_env) -> None:
    """Scenarios 4-6: off-topic refusal, missing fact refusal, and reworded query hit."""
    client, state, _db_url, _chroma = qa_env
    hr_pdf = _make_pdf(["HR Leave Policy: employees receive 20 days of paid annual leave."])
    assert _upload(client, "HR.pdf", hr_pdf).status_code == 202
    sid = client.post("/sessions").json()["session_id"]

    # 4. Off-topic question against HR documents
    r_off = client.post(
        "/ask",
        json={"session_id": sid, "question": "What is the capital of France?"},
    )
    assert r_off.status_code == 200
    assert r_off.json()["refused"] is True
    assert r_off.json()["answer"] == "I don't know"

    # 5. Question about something not in the documents (model refuses)
    state["reply"] = "I don't know"
    r_missing = client.post(
        "/ask",
        json={"session_id": sid, "question": "How many annual leave days for contractors in Mars?"},
    )
    assert r_missing.status_code == 200
    assert r_missing.json()["refused"] is True
    assert r_missing.json()["answer"] == "I don't know"

    # 6. Reworded question still finds HR.pdf page 1
    state["reply"] = "Employees receive 20 days of paid time off [S1]."
    r_reword = client.post(
        "/ask",
        json={"session_id": sid, "question": "How much paid time off and holidays do staff get?"},
    )
    assert r_reword.status_code == 200
    assert r_reword.json()["refused"] is False
    assert r_reword.json()["citations"] == [{"file_name": "HR.pdf", "page_number": 1}]


def test_validation_and_upload_error_scenarios(
    qa_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenarios 7-13: 422 empty/long, 400 non-PDF/corrupt/encrypted/scanned/oversized."""
    client, _state, db_url, _chroma = qa_env
    sid = client.post("/sessions").json()["session_id"]

    # 7 & 8. Empty and 2,500-char questions -> 422
    assert client.post("/ask", json={"session_id": sid, "question": "   "}).status_code == 422
    assert client.post("/ask", json={"session_id": sid, "question": "x" * 2500}).status_code == 422

    # 9. Non-PDF renamed to .pdf -> 400 with reason
    r_txt = _upload(client, "fake.pdf", b"Just plain text")
    assert r_txt.status_code == 400
    assert "PDF" in r_txt.json()["detail"]

    # 10. Corrupt PDF -> 400 and Document status='failed' with reason
    r_corrupt = _upload(client, "corrupt.pdf", b"%PDF-1.4\nbroken-data")
    assert r_corrupt.status_code == 400
    with get_session(db_url) as session:
        corrupt_doc = session.scalar(select(Document).where(Document.file_name == "corrupt.pdf"))
        assert corrupt_doc is not None
        assert corrupt_doc.status == "failed"
        assert corrupt_doc.error_message

    # 11. Password-protected PDF -> 400 with clear message
    plain = _make_pdf(["Confidential text."])
    enc_path = tmp_path / "enc.pdf"
    with pymupdf.open(stream=plain, filetype="pdf") as doc:
        doc.save(
            str(enc_path),
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw="owner",
            user_pw="user",
        )
    r_enc = _upload(client, "enc.pdf", enc_path.read_bytes())
    assert r_enc.status_code == 400
    assert "encrypted" in r_enc.json()["detail"].lower()

    # 12. Image-only / scanned PDF -> pages flagged needs_ocr=True, skip reason stored, doc stays ready
    monkeypatch.setenv("OCR_ENABLED", "false")
    scanned_pdf = _make_pdf(["", ""])
    r_scan = _upload(client, "scanned.pdf", scanned_pdf)
    assert r_scan.status_code == 202
    assert client.get(f"/jobs/{r_scan.json()['job_id']}").json()["status"] == "finished"
    with get_session(db_url) as session:
        scan_doc = session.scalar(select(Document).where(Document.file_name == "scanned.pdf"))
        assert scan_doc is not None
        assert scan_doc.status == "ready"
        pages = session.scalars(select(Page).where(Page.doc_id == scan_doc.doc_id)).all()
        assert len(pages) == 2
        assert all(p.needs_ocr is True for p in pages)
        assert all("ocr" in (p.ocr_error or "").lower() for p in pages)
    monkeypatch.delenv("OCR_ENABLED", raising=False)

    # 13. Oversized file over MAX_UPLOAD_MB -> rejected with 400
    monkeypatch.setenv("MAX_UPLOAD_MB", "0")
    r_big = _upload(client, "big.pdf", plain)
    assert r_big.status_code == 400


def test_duplicate_delete_and_concurrent_uploads(qa_env) -> None:
    """Scenarios 14-16: duplicate dedupe, full delete cleanup, and concurrent uploads."""
    client, state, db_url, chroma_dir = qa_env

    pdf_a = _make_pdf(["Annual leave policy: 20 days paid vacation."])
    pdf_b = _make_pdf(["Refund policy: submit receipts within 14 days."])

    # 14. Same file uploaded twice -> existing doc, no duplicate chunks
    first = _upload(client, "Leave.pdf", pdf_a).json()
    second = _upload(client, "Leave_dup.pdf", pdf_a).json()
    assert second["doc_id"] == first["doc_id"]
    assert second["duplicate"] is True
    with get_session(db_url) as session:
        assert session.scalar(select(func.count(Chunk.chunk_id))) == 1

    # 15. Delete removes Chroma vectors and SQLite rows, and questions no longer use it
    assert client.delete(f"/documents/{first['doc_id']}").status_code == 200
    assert vector_query(_semantic_embed(["leave"])[0], k=5, persist_dir=chroma_dir) == []
    with get_session(db_url) as session:
        assert session.scalar(select(func.count(Document.doc_id))) == 0
        assert session.scalar(select(func.count(Chunk.chunk_id))) == 0

    sid = client.post("/sessions").json()["session_id"]
    r_after_del = client.post("/ask", json={"session_id": sid, "question": "How many leave days?"})
    assert r_after_del.json()["refused"] is True

    # 16. Two concurrent uploads finish without SQLite database lock errors
    def _upload_one(item: tuple[str, bytes]) -> int:
        name, payload = item
        return _upload(client, name, payload).status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        statuses = list(pool.map(_upload_one, [("ConcurrentA.pdf", pdf_a), ("ConcurrentB.pdf", pdf_b)]))

    assert statuses == [202, 202]
    assert len(client.get("/documents").json()) == 2
    state["reply"] = "Both docs indexed [S1]."


def test_missing_key_embedding_retry_invalid_citation_and_unicode(
    qa_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenarios 17-20: 503 missing key, failed-upload retry, dropped invalid citation, Tamil/Unicode."""
    client, state, _db_url, _chroma = qa_env

    # 18. Embedding API failure during upload -> status failed, retry succeeds
    def _fail_embed(_texts: list[str]) -> list[list[float]]:
        raise RuntimeError("Embedding outage")

    monkeypatch.setattr("app.embeddings.embed_texts", _fail_embed)
    pdf_leave = _make_pdf(["Leave policy grants 20 days of annual leave."])
    r_fail = _upload(client, "RetryLeave.pdf", pdf_leave)
    assert r_fail.status_code == 202
    failed_docs = [d for d in client.get("/documents").json() if d["file_name"] == "RetryLeave.pdf"]
    assert failed_docs and failed_docs[0]["status"] == "failed"

    monkeypatch.setattr("app.embeddings.embed_texts", _semantic_embed)
    r_retry = _upload(client, "RetryLeave.pdf", pdf_leave)
    assert r_retry.status_code == 202
    retried_docs = [d for d in client.get("/documents").json() if d["file_name"] == "RetryLeave.pdf"]
    assert retried_docs and retried_docs[0]["status"] == "ready"

    # 17. Missing ANTHROPIC_API_KEY -> 503 with safe message, app keeps running
    sid = client.post("/sessions").json()["session_id"]
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    r_503 = client.post("/ask", json={"session_id": sid, "question": "How many leave days?"})
    assert r_503.status_code == 503
    assert "Traceback" not in r_503.text
    assert client.get("/health").status_code == 200
    monkeypatch.setenv("ANTHROPIC_API_KEY", "qa-anthropic-key")

    # 19. Invalid citation [S9] is dropped while valid answer still shown
    state["reply"] = "Employees receive 20 days [S1] [S9]."
    r_cite = client.post("/ask", json={"session_id": sid, "question": "How many leave days?"})
    assert r_cite.status_code == 200
    assert r_cite.json()["refused"] is False
    assert "[S9]" not in r_cite.json()["answer"]
    assert r_cite.json()["citations"] == [{"file_name": "RetryLeave.pdf", "page_number": 1}]

    # 20. Non-English (Tamil / Unicode) PDF indexes and answers without crashing
    nirmala = Path(r"C:\Windows\Fonts\Nirmala.ttc")
    tamil_text = (
        "தமிழ் விடுமுறை கொள்கை: ஊழியர்களுக்கு ஆண்டுக்கு 20 நாட்கள் விடுமுறை உண்டு."
        if nirmala.is_file()
        else "Café résumé naïve: employés reçoivent 20 jours de congé annuel."
    )
    unicode_pdf = _make_pdf([tamil_text], fontfile=str(nirmala) if nirmala.is_file() else None)
    assert _upload(client, "Tamil_Policy.pdf", unicode_pdf).status_code == 202
    state["reply"] = f"{tamil_text} [S1]"
    r_uni = client.post(
        "/ask",
        json={"session_id": sid, "question": "தமிழ் விடுமுறை நாட்கள் எத்தனை?"},
    )
    assert r_uni.status_code == 200
    assert r_uni.json()["refused"] is False


def test_feedback_persistence_restart_and_query_logs(
    qa_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenarios 21-23: feedback up/down, chat history survival across restart, and query_logs."""
    client, state, db_url, _chroma = qa_env
    pdf = _make_pdf(["Annual leave is 20 days."])
    assert _upload(client, "Policy.pdf", pdf).status_code == 202
    sid = client.post("/sessions").json()["session_id"]

    state["reply"] = "Annual leave is 20 days [S1]."
    ask1 = client.post("/ask", json={"session_id": sid, "question": "How many leave days?"}).json()
    ask2 = client.post("/ask", json={"session_id": sid, "question": "What is the capital of France?"}).json()

    # 21. Feedback up and down saved and retrievable
    assert client.post(f"/messages/{ask1['message_id']}/feedback", json={"feedback": "up"}).status_code == 200
    assert client.post(f"/messages/{ask2['message_id']}/feedback", json={"feedback": "down"}).status_code == 200

    # 22. History survives page refresh & simulated server restart (new TestClient)
    with TestClient(app) as restarted_client:
        history = restarted_client.get(
            f"/sessions/{sid}/messages",
            headers=client.headers,
        ).json()
        assert len(history) == 4
        feedbacks = {m["message_id"]: m["feedback"] for m in history}
        assert feedbacks[ask1["message_id"]] == "up"
        assert feedbacks[ask2["message_id"]] == "down"

    # 23. Every answer has latency_ms and cost_usd recorded in query_logs
    with get_session(db_url) as session:
        logs = session.scalars(select(QueryLog)).all()
        assert len(logs) == 2
        assert all(isinstance(log.latency_ms, int) and log.latency_ms >= 0 for log in logs)
        assert all(isinstance(log.cost_usd, float) and log.cost_usd >= 0.0 for log in logs)
