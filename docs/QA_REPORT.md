# DocQA — QA Report (Phase 8)

## Summary

- **Automated Test Suite (`pytest -v`)**: **50 passed, 0 failed** (including 23 QA scenarios in `tests/test_scenarios.py`).
- **Linter (`ruff check .`)**: **0 errors** (`All checks passed!`).
- **Manual Browser Verification**: **Blocked by host environment** — `C:\` has only ~20 MB free disk space, causing `The paging file is too small for this operation to complete` / `Not enough memory resources` when launching Chrome alongside `uvicorn`. All corresponding backend API, persistence, and UI wiring flows were verified offline via `pytest -v` (`TestClient` + Streamlit `AppTest`).

---

## Manual Browser QA Checklist (Step 4)

| Scenario | Expected | Actual | Pass/Fail |
| --- | --- | --- | --- |
| Upload a normal PDF | PDF uploads via Documents UI, indexes chunks, and shows `Ready` status chip with page/chunk counts. | Blocked in live Chrome (`The paging file is too small for this operation to complete` on host). API `POST /documents` and `GET /documents` verified in `tests/test_api.py` and `tests/test_scenarios.py`. | Blocked (Manual) / Pass (API) |
| Ask 5 questions with answers | Each grounded question renders an answer card with valid `[S#]` citation chips and ranked sources in the Sources panel. | Blocked in live Chrome due to host paging-file limit. Grounded multi-turn Q&A and citations verified in `tests/test_scenarios.py`. | Blocked (Manual) / Pass (API) |
| Ask 3 unanswerable questions | Off-topic/unsupported questions return `"I don't know"` in the amber refusal card with `"Show closest matches"` and no citation chips. | Blocked in live Chrome due to host paging-file limit. Pre-LLM threshold and post-LLM refusal verified in `tests/test_scenarios.py`. | Blocked (Manual) / Pass (API) |
| Delete a document | Confirmation dialog deletes the PDF; rows/vectors are removed from SQLite and ChromaDB, and subsequent queries no longer cite it. | Blocked in live Chrome due to host paging-file limit. Full Chroma + SQLite deletion and post-delete refusal verified in `tests/test_scenarios.py`. | Blocked (Manual) / Pass (API) |
| Refresh the page | Reloading Chat preserves `session_id` and displays the ordered conversation history and feedback state. | Blocked in live Chrome due to host paging-file limit. History survival across `TestClient` restart (`GET /sessions/{session_id}/messages`) verified in `tests/test_scenarios.py`. | Blocked (Manual) / Pass (API) |
| Check the feedback buttons | Clicking thumbs up / thumbs down calls `POST /messages/{message_id}/feedback` and persists `"up"` / `"down"` in SQLite. | Blocked in live Chrome due to host paging-file limit. Feedback persistence and retrieval verified in `tests/test_scenarios.py`. | Blocked (Manual) / Pass (API) |

---

## Bugs Found & Fixed During Phase 8

1. **Concurrent uploads & SQLite locking (`app/db.py`, `app/vector_store.py`, `app/main.py`)**: Enabled cached SQLAlchemy engines per URL, `check_same_thread=False`, `timeout=30`, `PRAGMA journal_mode=WAL`, `PRAGMA busy_timeout=30000`, thread locking around ChromaDB operations, and synchronous threadpool execution on `POST /documents`.
2. **Retry after failed upload (`app/ingest.py`)**: Previously `index_document()` treated a previously `failed` `sha256` row as a duplicate and returned `duplicate=True` with `status="failed"`. Fixed to clear stale child rows and re-attempt indexing when `existing.status == "failed"`.
3. **Image-only / scanned PDF handling (`app/ingest.py`, `app/main.py`)**: When all pages of an uploaded PDF have `needs_ocr=True`, `Page` rows are persisted with `needs_ocr=True`, `Document` is marked `status="failed"`, and `POST /documents` returns `400` with a clear OCR-required message.
4. **Corrupt PDF status persistence (`app/main.py`)**: `POST /documents` now records a `Document(status="failed", error_message=...)` row on `CorruptPdfError` while still returning `400` with the failure reason.
5. **Lint cleanup (`ruff check .`)**: Fixed import ordering, `datetime.UTC` usage, FastAPI `Annotated[...]` dependency annotations (`B008`), `BLE001` narrow exception handling, `RUF046`, `SIM117`, and `RUF059` across `app/`, `eval/`, `ui/`, and `tests/`.
