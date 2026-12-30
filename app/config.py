"""Application configuration loaded from environment variables."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv


def _get_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value is not None and value != "" else default


def _get_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value is not None and value != "" else default


def _get_float(name: str, default: float) -> float:
    value = os.getenv(name)
    return float(value) if value is not None and value != "" else default


def _get_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    lowered = value.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    return default


@dataclass(frozen=True)
class Settings:
    """Configuration settings for the DocQA application."""

    anthropic_api_key: str
    openai_api_key: str
    gemini_api_key: str
    llm_provider: str
    model_name: str
    gemini_model_name: str
    gemini_base_url: str
    max_tokens: int
    embedding_provider: str
    embedding_model: str
    gemini_embedding_model: str
    local_embedding_model: str
    embedding_batch_size: int
    embedding_max_retries: int
    chunk_size: int
    chunk_overlap: int
    top_k: int
    score_threshold: float
    max_upload_mb: int
    price_input_per_mtok: float
    price_output_per_mtok: float
    chroma_dir: str
    chroma_collection: str
    database_url: str
    upload_dir: str
    max_question_chars: int
    source_excerpt_chars: int
    samples_dir: str
    eval_questions_path: str
    eval_results_dir: str
    eval_chunk_sizes: str
    chars_per_token: int
    chunk_overlap_ratio: float
    api_url: str
    cors_origins: str
    frontend_port: int
    ocr_enabled: bool
    ocr_langs: str
    ocr_dpi: int
    ocr_min_confidence: float
    tesseract_cmd: str
    page_images_dir: str
    retrieval_mode: str
    rerank_enabled: bool
    rerank_model: str
    rerank_threshold: float
    rrf_k: int
    candidate_k: int
    jwt_secret: str
    jwt_expire_minutes: int
    redis_url: str
    rq_queue_name: str
    summary_direct_char_limit: int
    summary_pages_per_batch: int


def get_settings() -> Settings:
    """Load environment variables from .env and return typed application settings."""
    load_dotenv(override=False)
    return Settings(
        anthropic_api_key=_get_str("ANTHROPIC_API_KEY", ""),
        openai_api_key=_get_str("OPENAI_API_KEY", ""),
        gemini_api_key=_get_str("GEMINI_API_KEY", ""),
        llm_provider=_get_str("LLM_PROVIDER", "anthropic"),
        model_name=_get_str("MODEL_NAME", "claude-sonnet-4-20250514"),
        gemini_model_name=_get_str("GEMINI_MODEL_NAME", "gemini-3.5-flash-lite"),
        gemini_base_url=_get_str(
            "GEMINI_BASE_URL",
            "https://generativelanguage.googleapis.com/v1beta",
        ),
        max_tokens=_get_int("MAX_TOKENS", 800),
        embedding_provider=_get_str("EMBEDDING_PROVIDER", "openai"),
        embedding_model=_get_str("EMBEDDING_MODEL", "text-embedding-3-small"),
        gemini_embedding_model=_get_str("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"),
        local_embedding_model=_get_str("LOCAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        embedding_batch_size=_get_int("EMBEDDING_BATCH_SIZE", 100),
        embedding_max_retries=_get_int("EMBEDDING_MAX_RETRIES", 3),
        chunk_size=_get_int("CHUNK_SIZE", 2000),
        chunk_overlap=_get_int("CHUNK_OVERLAP", 300),
        top_k=_get_int("TOP_K", 5),
        score_threshold=_get_float("SCORE_THRESHOLD", 0.35),
        max_upload_mb=_get_int("MAX_UPLOAD_MB", 20),
        price_input_per_mtok=_get_float("PRICE_INPUT_PER_MTOK", 3.0),
        price_output_per_mtok=_get_float("PRICE_OUTPUT_PER_MTOK", 15.0),
        chroma_dir=_get_str("CHROMA_DIR", "data/chroma"),
        chroma_collection=_get_str("CHROMA_COLLECTION", "docs"),
        database_url=_get_str("DATABASE_URL", "sqlite:///data/app.db"),
        upload_dir=_get_str("UPLOAD_DIR", "data/uploads"),
        max_question_chars=_get_int("MAX_QUESTION_CHARS", 2000),
        source_excerpt_chars=_get_int("SOURCE_EXCERPT_CHARS", 300),
        samples_dir=_get_str("SAMPLES_DIR", "data/samples"),
        eval_questions_path=_get_str("EVAL_QUESTIONS_PATH", "eval/questions.csv"),
        eval_results_dir=_get_str("EVAL_RESULTS_DIR", "eval"),
        eval_chunk_sizes=_get_str("EVAL_CHUNK_SIZES", "300,500,800"),
        chars_per_token=_get_int("CHARS_PER_TOKEN", 4),
        chunk_overlap_ratio=_get_float("CHUNK_OVERLAP_RATIO", 0.15),
        api_url=_get_str("API_URL", "http://localhost:8000"),
        cors_origins=_get_str(
            "CORS_ORIGINS",
            "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173",
        ),
        frontend_port=_get_int("FRONTEND_PORT", 3000),
        ocr_enabled=_get_bool("OCR_ENABLED", True),
        ocr_langs=_get_str("OCR_LANGS", "eng+tam"),
        ocr_dpi=_get_int("OCR_DPI", 300),
        ocr_min_confidence=_get_float("OCR_MIN_CONFIDENCE", 60.0),
        tesseract_cmd=_get_str("TESSERACT_CMD", ""),
        page_images_dir=_get_str("PAGE_IMAGES_DIR", "data/page_images"),
        retrieval_mode=_get_str("RETRIEVAL_MODE", "hybrid").strip().lower(),
        rerank_enabled=_get_bool("RERANK_ENABLED", False),
        rerank_model=_get_str("RERANK_MODEL", "BAAI/bge-reranker-v2-m3"),
        rerank_threshold=_get_float("RERANK_THRESHOLD", 0.0),
        rrf_k=_get_int("RRF_K", 60),
        candidate_k=_get_int("CANDIDATE_K", 20),
        jwt_secret=_get_str("JWT_SECRET", ""),
        jwt_expire_minutes=_get_int("JWT_EXPIRE_MINUTES", 1440),
        redis_url=_get_str("REDIS_URL", "redis://localhost:6379/0"),
        rq_queue_name=_get_str("RQ_QUEUE_NAME", "ingest"),
        summary_direct_char_limit=_get_int("SUMMARY_DIRECT_CHAR_LIMIT", 80000),
        summary_pages_per_batch=_get_int("SUMMARY_PAGES_PER_BATCH", 8),
    )


settings: Settings = get_settings()
