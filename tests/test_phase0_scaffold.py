"""Tests for Phase 0 project scaffold and configuration loading."""

import csv
import importlib
from pathlib import Path

import pytest

from app.config import Settings, get_settings

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_required_files_exist() -> None:
    """Verify all Phase 0 directories and files are present."""
    expected_files = [
        "app/__init__.py",
        "app/main.py",
        "app/config.py",
        "app/ingest.py",
        "app/embeddings.py",
        "app/vector_store.py",
        "app/retrieve.py",
        "app/answer.py",
        "app/db.py",
        "ui/streamlit_app.py",
        "eval/questions.csv",
        "tests/__init__.py",
        "data/.gitkeep",
        "requirements.txt",
        ".env.example",
        ".gitignore",
        "README.md",
    ]
    for rel_path in expected_files:
        assert (ROOT_DIR / rel_path).is_file(), f"Missing expected file: {rel_path}"


def test_app_modules_importable() -> None:
    """Ensure all scaffold modules in app/ import cleanly without side effects."""
    module_names = [
        "app",
        "app.main",
        "app.config",
        "app.ingest",
        "app.embeddings",
        "app.vector_store",
        "app.retrieve",
        "app.answer",
        "app.db",
    ]
    for name in module_names:
        module = importlib.import_module(name)
        assert module.__doc__, f"Expected module docstring in {name}"


def test_config_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify default configuration values when env vars are unset."""
    env_keys = [
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "MODEL_NAME",
        "EMBEDDING_PROVIDER",
        "EMBEDDING_MODEL",
        "CHUNK_SIZE",
        "CHUNK_OVERLAP",
        "TOP_K",
        "SCORE_THRESHOLD",
        "MAX_UPLOAD_MB",
        "PRICE_INPUT_PER_MTOK",
        "PRICE_OUTPUT_PER_MTOK",
    ]
    for key in env_keys:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)

    cfg = get_settings()
    assert isinstance(cfg, Settings)
    assert cfg.chunk_size == 2000
    assert cfg.chunk_overlap == 300
    assert cfg.top_k == 5
    assert cfg.score_threshold == 0.35
    assert cfg.max_upload_mb == 20


def test_config_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify configuration values read overrides from environment variables."""
    monkeypatch.setattr("app.config.load_dotenv", lambda **kwargs: False)
    monkeypatch.setenv("CHUNK_SIZE", "800")
    monkeypatch.setenv("CHUNK_OVERLAP", "120")
    monkeypatch.setenv("TOP_K", "3")
    monkeypatch.setenv("SCORE_THRESHOLD", "0.45")
    monkeypatch.setenv("MAX_UPLOAD_MB", "10")
    monkeypatch.setenv("MODEL_NAME", "fake-model")

    cfg = get_settings()
    assert cfg.chunk_size == 800
    assert cfg.chunk_overlap == 120
    assert cfg.top_k == 3
    assert cfg.score_threshold == 0.45
    assert cfg.max_upload_mb == 10
    assert cfg.model_name == "fake-model"


def test_eval_questions_csv_header() -> None:
    """Verify eval/questions.csv contains the required header columns."""
    csv_path = ROOT_DIR / "eval" / "questions.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == [
        "question_id",
        "question",
        "expected_file",
        "expected_page",
        "expected_answer",
    ]


def test_requirements_env_example_and_gitignore() -> None:
    """Verify required packages, env keys, and gitignore patterns are declared."""
    reqs = (ROOT_DIR / "requirements.txt").read_text(encoding="utf-8").splitlines()
    expected_reqs = {
        "fastapi",
        "uvicorn",
        "streamlit",
        "pymupdf",
        "langchain-text-splitters",
        "chromadb",
        "openai",
        "anthropic",
        "sqlalchemy",
        "python-dotenv",
        "pandas",
        "pytest",
        "httpx",
        "python-multipart",
    }
    assert expected_reqs.issubset({line.strip() for line in reqs if line.strip()})

    env_lines = (ROOT_DIR / ".env.example").read_text(encoding="utf-8").splitlines()
    env_keys = {line.split("=", 1)[0].strip() for line in env_lines if "=" in line}
    expected_env_keys = {
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "MODEL_NAME",
        "EMBEDDING_PROVIDER",
        "EMBEDDING_MODEL",
        "CHUNK_SIZE",
        "CHUNK_OVERLAP",
        "TOP_K",
        "SCORE_THRESHOLD",
        "MAX_UPLOAD_MB",
        "PRICE_INPUT_PER_MTOK",
        "PRICE_OUTPUT_PER_MTOK",
    }
    assert expected_env_keys.issubset(env_keys)

    gitignore_lines = {
        line.strip()
        for line in (ROOT_DIR / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    assert {".env", "data/", "__pycache__/", ".venv/", "*.pyc"}.issubset(gitignore_lines)
