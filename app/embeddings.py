"""Embedding model client and helper functions."""

import logging
import time
from collections.abc import Callable
from typing import Any

import httpx
from openai import OpenAI, OpenAIError

from app.config import get_settings

logger = logging.getLogger(__name__)


def _embed_batch_with_retry(
    batch: list[str],
    embed_batch_fn: Callable[[list[str]], list[list[float]]],
    max_retries: int,
    sleep_fn: Callable[[float], None],
) -> list[list[float]]:
    """Call an embedding batch function with exponential backoff retries."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            return embed_batch_fn(batch)
        except (httpx.HTTPError, OpenAIError, OSError, RuntimeError, ValueError) as exc:
            last_exc = exc
            if attempt == max_retries - 1:
                break
            delay = float(2**attempt)
            logger.warning(
                "Embedding batch failed on attempt %d/%d (%s); retrying in %.1fs",
                attempt + 1,
                max_retries,
                exc,
                delay,
            )
            sleep_fn(delay)

    assert last_exc is not None
    raise last_exc


def _resolve_model_for_provider(
    embedding_model: str,
    provider_default: str,
) -> str:
    """Use provider default when EMBEDDING_MODEL still holds the OpenAI default."""
    if not embedding_model or embedding_model == "text-embedding-3-small":
        return provider_default
    return embedding_model


def embed_texts(
    texts: list[str],
    *,
    client: Any | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[list[float]]:
    """Embed a list of texts in batches of 100 using the configured provider."""
    if not texts:
        return []

    settings = get_settings()
    provider = settings.embedding_provider.strip().lower()
    batch_size = max(1, settings.embedding_batch_size)
    max_retries = max(1, settings.embedding_max_retries)

    if provider == "openai":
        if client is None and not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY must be set when EMBEDDING_PROVIDER=openai.")
        openai_client = client if client is not None else OpenAI(api_key=settings.openai_api_key)

        def _call_openai(batch: list[str]) -> list[list[float]]:
            response = openai_client.embeddings.create(
                model=settings.embedding_model,
                input=batch,
            )
            return [list(item.embedding) for item in response.data]

        embed_batch_fn = _call_openai
    elif provider == "gemini":
        if client is None and not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY must be set when EMBEDDING_PROVIDER=gemini.")
        model_name = _resolve_model_for_provider(
            settings.embedding_model,
            settings.gemini_embedding_model,
        )
        normalized_model = model_name.removeprefix("models/")
        base_url = settings.gemini_base_url.rstrip("/")

        def _call_gemini(batch: list[str]) -> list[list[float]]:
            url = f"{base_url}/models/{normalized_model}:batchEmbedContents"
            payload = {
                "requests": [
                    {
                        "model": f"models/{normalized_model}",
                        "content": {"parts": [{"text": text}]},
                    }
                    for text in batch
                ]
            }
            if client is not None:
                response = client.post(
                    url,
                    params={"key": settings.gemini_api_key},
                    json=payload,
                )
            else:
                with httpx.Client(timeout=60.0) as http_client:
                    response = http_client.post(
                        url,
                        params={"key": settings.gemini_api_key},
                        json=payload,
                    )
            response.raise_for_status()
            data = response.json()
            return [list(map(float, item["values"])) for item in data["embeddings"]]

        embed_batch_fn = _call_gemini
    elif provider == "local":
        model_name = _resolve_model_for_provider(
            settings.embedding_model,
            settings.local_embedding_model,
        )
        if client is not None:
            local_model = client
        else:
            from sentence_transformers import SentenceTransformer

            local_model = SentenceTransformer(model_name)

        def _call_local(batch: list[str]) -> list[list[float]]:
            vectors = local_model.encode(batch, convert_to_numpy=False)
            return [list(map(float, vec)) for vec in vectors]

        embed_batch_fn = _call_local
    else:
        raise ValueError(f"Unsupported EMBEDDING_PROVIDER: {settings.embedding_provider}")

    all_vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        all_vectors.extend(_embed_batch_with_retry(batch, embed_batch_fn, max_retries, sleep_fn))
    return all_vectors
