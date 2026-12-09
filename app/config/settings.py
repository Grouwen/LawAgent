from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application configuration loaded from environment / .env."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---------- app ----------
    app_name: str = "LawAgent"
    app_version: str = "0.1.0"
    app_env: str = "development"
    debug: bool = False
    host: str = "127.0.0.1"
    port: int = 8000
    api_prefix: str = "/api/v1"
    log_level: str = "INFO"
    log_file: Path = PROJECT_ROOT / "logs" / "app.log"
    logs_dir: Path = PROJECT_ROOT / "logs"
    cors_origins: Annotated[list[str], NoDecode] = ["*"]

    # ---------- database ----------
    database_url: str = "postgresql://lawagent:lawagent@127.0.0.1:5432/lawagent"
    db_min_pool: int = 1
    db_max_pool: int = 10

    # ---------- main LLM (anthropic 或 openai 兼容接口) ----------
    llm_provider: Literal["anthropic", "openai"] = "anthropic"
    llm_base_url: str = "https://api.anthropic.com"
    llm_api_key: str = ""
    llm_model: str = "claude-sonnet-4-5"
    llm_temperature: float = 0.2
    llm_max_tokens: int = 4096
    llm_timeout_seconds: int = 120
    llm_max_retries: int = 2

    # ---------- embedding (OpenAI-compatible) ----------
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_api_key: str = ""
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536
    embedding_batch_size: int = 32

    # ---------- tavily ----------
    tavily_api_key: str = ""
    tavily_max_results: int = 5

    # ---------- browser ----------
    browser_headless: bool = False
    browser_kind: Literal["chromium", "chrome"] = "chromium"
    browser_profile: str | None = None
    browser_user_data_dir: Path = PROJECT_ROOT / "browser_profile"
    browser_executable_path: str | None = None
    browser_max_steps: int = 40
    browser_timeout_seconds: int = 600
    # Mandatory: the sub-agent's model context window, in tokens. browser-use
    # compacts the sub-agent's history at 65% of it, and its character budget
    # follows it (4 chars/token); without the real value it falls back to
    # 240k chars and compacts far too late. An empty or missing value is a
    # startup error on purpose.
    browser_context_window: int | None = Field(default=None, validate_default=True)
    browser_llm_provider: Literal["anthropic", "openai"] | None = None
    browser_llm_model: str | None = None
    browser_llm_base_url: str | None = None
    browser_llm_api_key: str | None = None
    browser_llm_temperature: float = 0.0
    # Sub-agent output budget per response. Pydantic AI's default (16,384) can be
    # used up by hidden thinking before a tool call is emitted; a higher explicit
    # cap leaves room for both. The provider must accept it.
    browser_llm_max_tokens: int = Field(default=32768, ge=256, le=400_000)
    # Hidden thinking consumes the output budget. "off" disables it; "low" keeps
    # some planning room. Sent only to Anthropic-style models.
    browser_llm_thinking: Literal["off", "low", "medium", "high"] = "low"

    # ---------- agent ----------
    agent_max_iterations: int = 12
    agent_max_history_turns: int = 20
    data_freshness_days: int = 180
    retriever_top_k: int = 6
    retriever_score_threshold: float = 0.15
    chunk_size: int = 900
    chunk_overlap: int = 120
    max_chunks_per_document: int = 2000

    # ---------- fetch ----------
    fetch_max_bytes: int = 50 * 1024 * 1024
    fetch_timeout_seconds: int = 60
    browse_output_max_chars: int = 16000

    # ---------- directories ----------
    prompts_dir: Path = PROJECT_ROOT / "prompts"
    skills_dir: Path = PROJECT_ROOT / "app" / "agent" / "skills"
    agent_space_dir: Path = PROJECT_ROOT / "agent_space"
    # The runtime description sent as the first block of the system message.
    agent_doc_path: Path = PROJECT_ROOT / "app" / "agent" / "Agent.md"

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_csv(cls, value: object) -> object:
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @field_validator("llm_provider", mode="before")
    @classmethod
    def _default_llm_provider(cls, value: object) -> object:
        # .env 里留空（LLM_PROVIDER=）视为默认 anthropic，而不是启动报错。
        if isinstance(value, str) and not value.strip():
            return "anthropic"
        return value

    @field_validator("browser_llm_provider", mode="before")
    @classmethod
    def _unset_browser_llm_provider(cls, value: object) -> object:
        # .env 里留空（BROWSER_LLM_PROVIDER=）视为未设置，跟随主模型协议。
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def _inherit_browser_llm_provider(self) -> "Settings":
        if self.browser_llm_provider is None:
            self.browser_llm_provider = self.llm_provider
        return self

    @field_validator("browser_context_window", mode="before")
    @classmethod
    def _require_browser_context_window(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            raise ValueError(
                "必须配置 BROWSER_CONTEXT_WINDOW：浏览器子代理模型的上下文窗口（单位 token）。"
                "留空或缺失时应用不会启动。"
            )
        return value

    @field_validator("browser_context_window")
    @classmethod
    def _check_browser_context_window(cls, value: int) -> int:
        if value < 4096:
            raise ValueError("BROWSER_CONTEXT_WINDOW 至少为 4096（token）")
        return value

    @field_validator(
        "log_file",
        "logs_dir",
        "browser_user_data_dir",
        "prompts_dir",
        "skills_dir",
        "agent_space_dir",
        "agent_doc_path",
        mode="after",
    )
    @classmethod
    def _resolve_path(cls, value: Path) -> Path:
        if value.is_absolute():
            return value
        return (PROJECT_ROOT / value).resolve()

    @property
    def recursion_limit(self) -> int:
        return max(25, self.agent_max_iterations * 2 + 5)

    @property
    def effective_browser_llm_model(self) -> str:
        return self.browser_llm_model or self.llm_model

    @property
    def effective_browser_llm_base_url(self) -> str:
        return self.browser_llm_base_url or self.llm_base_url

    @property
    def effective_browser_llm_api_key(self) -> str:
        return self.browser_llm_api_key or self.llm_api_key

    @property
    def memory_dir(self) -> Path:
        return self.agent_space_dir / "memories"

    @property
    def downloads_dir(self) -> Path:
        return self.agent_space_dir / "downloads"

    @property
    def browse_trace_dir(self) -> Path:
        """Step-by-step record of every browse call (what the sub-agent did)."""
        return self.agent_space_dir / "browse_traces"

    @property
    def uploads_dir(self) -> Path:
        """User-uploaded chat images, keyed by image id, never deleted."""
        return self.agent_space_dir / "uploads"

    def ensure_directories(self) -> None:
        for directory in (
            self.logs_dir,
            self.agent_space_dir,
            self.memory_dir,
            self.downloads_dir,
            self.browse_trace_dir,
            self.uploads_dir,
            self.browser_user_data_dir,
            self.prompts_dir,
            self.skills_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()