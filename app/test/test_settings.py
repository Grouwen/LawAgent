from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.agent.core.llm import build_browser_llm, build_chat_model
from app.config.settings import Settings


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {"browser_context_window": 64000, **overrides}
    return Settings(_env_file=None, **values)


def test_browser_context_window_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BROWSER_CONTEXT_WINDOW", raising=False)
    with pytest.raises(ValidationError, match="BROWSER_CONTEXT_WINDOW"):
        Settings(_env_file=None)


def test_empty_browser_context_window_fails() -> None:
    with pytest.raises(ValidationError, match="BROWSER_CONTEXT_WINDOW"):
        Settings(_env_file=None, browser_context_window="")


def test_browser_context_window_must_be_sane() -> None:
    with pytest.raises(ValidationError, match="至少为 4096"):
        Settings(_env_file=None, browser_context_window=1024)


def test_browser_context_window_is_read_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BROWSER_CONTEXT_WINDOW", "128000")
    settings = Settings(_env_file=None)
    assert settings.browser_context_window == 128000


def test_anthropic_browser_model_gets_the_window_without_losing_capabilities() -> None:
    settings = _settings(
        browser_llm_provider="anthropic",
        browser_context_window=65536,
    )
    llm = build_browser_llm(settings)
    assert llm.context_window == 65536
    # A partial profile override merges over the inferred one.
    assert llm.profile["supports_tools"] is True
    assert llm.profile["supports_image_input"] is True


def test_anthropic_browser_model_gets_the_output_budget_and_thinking() -> None:
    settings = _settings(
        browser_llm_provider="anthropic",
        browser_llm_max_tokens=32768,
        browser_llm_thinking="low",
    )
    llm = build_browser_llm(settings)
    assert llm.settings["max_tokens"] == 32768
    assert llm.settings["thinking"] == "low"


def test_browser_thinking_off_maps_to_false() -> None:
    settings = _settings(browser_llm_provider="anthropic", browser_llm_thinking="off")
    llm = build_browser_llm(settings)
    assert llm.settings["thinking"] is False


def test_openai_browser_model_gets_the_output_budget() -> None:
    settings = _settings(
        browser_llm_provider="openai",
        browser_context_window=32768,
        browser_llm_base_url="http://127.0.0.1:9/v1",
        browser_llm_max_tokens=16384,
    )
    llm = build_browser_llm(settings)
    assert llm.settings["max_tokens"] == 16384
    # Anthropic-only setting: the OpenAI chat branch must not receive it.
    assert "thinking" not in llm.settings


def test_browser_output_settings_are_read_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BROWSER_CONTEXT_WINDOW", "128000")
    monkeypatch.setenv("BROWSER_LLM_MAX_TOKENS", "65536")
    monkeypatch.setenv("BROWSER_LLM_THINKING", "off")
    settings = Settings(_env_file=None)
    assert settings.browser_llm_max_tokens == 65536
    assert settings.browser_llm_thinking == "off"


def test_openai_browser_model_gets_the_window_without_losing_compat_flags() -> None:
    settings = _settings(
        browser_llm_provider="openai",
        browser_context_window=32768,
        browser_llm_base_url="http://127.0.0.1:9/v1",
    )
    llm = build_browser_llm(settings)
    assert llm.context_window == 32768
    # browser-use's compatibility flags survive the override.
    assert llm.profile["openai_supports_strict_tool_definition"] is False

def test_chat_model_defaults_to_anthropic() -> None:
    from langchain_anthropic import ChatAnthropic

    settings = _settings(llm_api_key="test-key")
    model = build_chat_model(settings)
    assert isinstance(model, ChatAnthropic)


def test_chat_model_openai_provider_builds_chat_openai() -> None:
    from langchain_openai import ChatOpenAI

    settings = _settings(
        llm_provider="openai",
        llm_api_key="test-key",
        llm_base_url="https://example.com/v1",
        llm_max_tokens=8192,
    )
    model = build_chat_model(settings)
    assert isinstance(model, ChatOpenAI)
    assert model.model_name == settings.llm_model
    assert model.max_tokens == 8192
    assert model.streaming is True


def test_browser_llm_provider_empty_follows_main() -> None:
    settings = _settings(llm_provider="openai", browser_llm_provider="")
    assert settings.browser_llm_provider == "openai"

    settings = _settings(llm_provider="anthropic", browser_llm_provider=None)
    assert settings.browser_llm_provider == "anthropic"


def test_browser_llm_provider_explicit_wins() -> None:
    settings = _settings(llm_provider="openai", browser_llm_provider="anthropic")
    assert settings.browser_llm_provider == "anthropic"
