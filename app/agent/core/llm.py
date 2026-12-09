from __future__ import annotations

import logging
from typing import Any

from langchain_anthropic import ChatAnthropic
from pydantic import SecretStr

from app.config.settings import Settings

logger = logging.getLogger(__name__)


def build_chat_model(settings: Settings) -> Any:
    """The main conversation model, mirroring build_browser_llm's provider
    switch: an Anthropic-compatible or OpenAI-compatible endpoint, chosen by
    LLM_PROVIDER. Both stream; usage tracking falls back to estimation when a
    gateway does not report token counts.
    """
    if not settings.llm_api_key:
        logger.warning("LLM_API_KEY 未配置，对话请求会失败")

    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.llm_model,
            api_key=SecretStr(settings.llm_api_key or "not-needed"),
            base_url=settings.llm_base_url or None,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
            streaming=True,
        )

    return ChatAnthropic(
        model=settings.llm_model,
        api_key=SecretStr(settings.llm_api_key or "not-needed"),
        base_url=settings.llm_base_url or None,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
        streaming=True,
    )


def build_browser_llm(settings: Settings) -> Any:
    """Browser-use 1.x accepts a Pydantic AI model or a browser-use Chat model.

    Its built-in ChatAnthropic does not expose base_url, so for an
    Anthropic-compatible endpoint we build the Pydantic AI model directly.

    The mandatory BROWSER_CONTEXT_WINDOW is handed to the model as a partial
    profile override: browser-use reads it to compact the sub-agent's history
    and to size its character budget. A partial profile merges over the inferred
    one, so tool/image capabilities stay intact.
    """
    model = settings.effective_browser_llm_model
    api_key = settings.effective_browser_llm_api_key or "not-needed"
    base_url = settings.effective_browser_llm_base_url
    window = settings.browser_context_window
    if window is None:  # Settings rejects this at startup
        raise RuntimeError("BROWSER_CONTEXT_WINDOW 未配置")

    if settings.browser_llm_provider == "openai":
        from browser_use.llm import compatible_profile
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.openai import OpenAIProvider
        from pydantic_ai.settings import ModelSettings

        provider = OpenAIProvider(api_key=api_key, base_url=base_url or None)
        profile = {**compatible_profile(), "context_window": window}
        return OpenAIChatModel(
            model,
            provider=provider,
            profile=profile,
            settings=ModelSettings(
                temperature=settings.browser_llm_temperature,
                max_tokens=settings.browser_llm_max_tokens,
            ),
        )

    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.profiles import ModelProfile
    from pydantic_ai.providers.anthropic import AnthropicProvider
    from pydantic_ai.settings import ModelSettings

    thinking: bool | str = (
        False if settings.browser_llm_thinking == "off" else settings.browser_llm_thinking
    )
    provider = AnthropicProvider(api_key=api_key, base_url=base_url or None)
    return AnthropicModel(
        model,
        provider=provider,
        profile=ModelProfile(context_window=window),
        settings=ModelSettings(
            max_tokens=settings.browser_llm_max_tokens,
            thinking=thinking,
        ),
    )


def redact_key(key: str) -> str:
    if not key:
        return "未配置"
    if len(key) <= 8:
        return "***"
    return f"{key[:4]}***{key[-4:]}"