from __future__ import annotations

from langchain_openai import OpenAIEmbeddings
from pydantic import SecretStr

from app.config.settings import Settings


def build_embeddings(settings: Settings) -> OpenAIEmbeddings:
    """OpenAI-compatible embedding client.

    `check_embedding_ctx_length=False` sends raw text instead of tiktoken token
    arrays, which most third-party OpenAI-compatible endpoints require.
    """
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=SecretStr(settings.embedding_api_key or "not-needed"),
        base_url=settings.embedding_base_url,
        check_embedding_ctx_length=False,
        chunk_size=settings.embedding_batch_size,
        max_retries=2,
        timeout=60,
        model_kwargs={"encoding_format": "float"},
    )