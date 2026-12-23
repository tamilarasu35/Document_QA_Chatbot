"""Application configuration loaded from environment variables."""

from dataclasses import dataclass
import os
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


@dataclass(frozen=True)
class Settings:
    """Configuration settings for the DocQA application."""

    anthropic_api_key: str
    openai_api_key: str
    model_name: str
    embedding_provider: str
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    score_threshold: float
    max_upload_mb: int
    price_input_per_mtok: float
    price_output_per_mtok: float


def get_settings() -> Settings:
    """Load environment variables from .env and return typed application settings."""
    load_dotenv(override=False)
    return Settings(
        anthropic_api_key=_get_str("ANTHROPIC_API_KEY", ""),
        openai_api_key=_get_str("OPENAI_API_KEY", ""),
        model_name=_get_str("MODEL_NAME", "claude-sonnet-4-20250514"),
        embedding_provider=_get_str("EMBEDDING_PROVIDER", "openai"),
        embedding_model=_get_str("EMBEDDING_MODEL", "text-embedding-3-small"),
        chunk_size=_get_int("CHUNK_SIZE", 2000),
        chunk_overlap=_get_int("CHUNK_OVERLAP", 300),
        top_k=_get_int("TOP_K", 5),
        score_threshold=_get_float("SCORE_THRESHOLD", 0.35),
        max_upload_mb=_get_int("MAX_UPLOAD_MB", 20),
        price_input_per_mtok=_get_float("PRICE_INPUT_PER_MTOK", 3.0),
        price_output_per_mtok=_get_float("PRICE_OUTPUT_PER_MTOK", 15.0),
    )


settings: Settings = get_settings()
