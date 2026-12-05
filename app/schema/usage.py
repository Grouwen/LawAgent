from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

_COMPONENTS = ("main_llm", "browser_llm", "embedding")


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _cost(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return dict(value.model_dump())
    return {}


@dataclass(slots=True)
class TokenUsage:
    """Normalized token usage.

    `input_tokens` is the total prompt size including cached tokens; cache_read /
    cache_creation are subsets, not additive. `total_tokens` is input + output.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    total_tokens: int = 0
    requests: int = 0
    cost_usd: float | None = None
    model: str | None = None
    estimated: bool = False
    duration_ms: int | None = None

    @property
    def reported(self) -> bool:
        return bool(
            self.input_tokens
            or self.output_tokens
            or self.cache_read_tokens
            or self.cache_creation_tokens
        )

    @classmethod
    def from_anthropic_usage(cls, usage: Any, model: str | None = None) -> TokenUsage:
        if not usage:
            return cls(model=model)
        details = _as_dict(usage.get("input_token_details"))
        input_tokens = _int(usage.get("input_tokens"))
        output_tokens = _int(usage.get("output_tokens"))
        total = _int(usage.get("total_tokens")) or (input_tokens + output_tokens)
        return cls(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=_int(details.get("cache_read")),
            cache_creation_tokens=_int(details.get("cache_creation")),
            total_tokens=total,
            requests=1,
            model=model,
        )

    @classmethod
    def from_browser_usage(
        cls,
        usage: Any,
        model: str | None = None,
        cost_usd: float | None = None,
        duration_ms: int | None = None,
    ) -> TokenUsage:
        if not usage:
            return cls(model=model, cost_usd=cost_usd, duration_ms=duration_ms)
        base_input = _int(usage.get("input"))
        cache_read = _int(usage.get("cache_read"))
        cache_creation = _int(usage.get("cache_write"))
        output_tokens = _int(usage.get("output"))
        input_tokens = base_input + cache_read + cache_creation
        return cls(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read,
            cache_creation_tokens=cache_creation,
            total_tokens=input_tokens + output_tokens,
            requests=_int(usage.get("requests")) or 1,
            cost_usd=cost_usd,
            model=model,
            duration_ms=duration_ms,
        )

    @classmethod
    def from_embedding_estimate(
        cls,
        tokens: int,
        model: str | None = None,
        requests: int = 1,
    ) -> TokenUsage:
        tokens = max(0, _int(tokens))
        return cls(
            input_tokens=tokens,
            total_tokens=tokens,
            requests=requests,
            model=model,
            estimated=True,
        )

    @classmethod
    def from_dict(cls, data: Any) -> TokenUsage:
        """Read a `to_dict()` shape (also the usage_events column names)."""
        data = _as_dict(data)
        duration = data.get("duration_ms")
        return cls(
            input_tokens=_int(data.get("input_tokens")),
            output_tokens=_int(data.get("output_tokens")),
            cache_read_tokens=_int(data.get("cache_read_tokens")),
            cache_creation_tokens=_int(data.get("cache_creation_tokens")),
            total_tokens=_int(data.get("total_tokens")),
            requests=_int(data.get("requests")),
            cost_usd=_cost(data.get("cost_usd")),
            model=data.get("model"),
            estimated=bool(data.get("estimated")),
            duration_ms=_int(duration) if duration is not None else None,
        )

    def add(self, other: TokenUsage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_tokens += other.cache_read_tokens
        self.cache_creation_tokens += other.cache_creation_tokens
        self.total_tokens += other.total_tokens
        self.requests += other.requests
        if other.cost_usd is not None:
            self.cost_usd = (self.cost_usd or 0.0) + other.cost_usd
        self.model = self.model or other.model
        self.estimated = self.estimated or other.estimated
        if other.duration_ms is not None:
            self.duration_ms = (self.duration_ms or 0) + other.duration_ms

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class UsageTracker:
    """Usage of one streaming request, assembled from the blocks the stream repeats.

    Anthropic-style streams report cumulative usage more than once
    (`message_start`, then `message_delta`) and which block is complete varies:
    the official API fills in the prompt size first and the output count last,
    while some compatible gateways open with a prompt pre-count and report the
    billed prompt size only at the end. Summing the blocks over-counts and
    keeping the peak keeps the pre-count, so every field takes the latest
    non-zero value seen.
    """

    base_input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    output_tokens: int = 0
    model: str | None = None
    reports: int = 0

    def observe(self, usage: TokenUsage) -> None:
        # The model name may travel on a chunk that carries no counts.
        self.model = usage.model or self.model
        if not usage.reported:
            return
        self.reports += 1
        base = max(
            0,
            usage.input_tokens - usage.cache_read_tokens - usage.cache_creation_tokens,
        )
        if base:
            self.base_input_tokens = base
        if usage.cache_read_tokens:
            self.cache_read_tokens = usage.cache_read_tokens
        if usage.cache_creation_tokens:
            self.cache_creation_tokens = usage.cache_creation_tokens
        if usage.output_tokens:
            self.output_tokens = usage.output_tokens

    def result(self) -> TokenUsage | None:
        if not self.reports:
            return None
        input_tokens = (
            self.base_input_tokens + self.cache_read_tokens + self.cache_creation_tokens
        )
        return TokenUsage(
            input_tokens=input_tokens,
            output_tokens=self.output_tokens,
            cache_read_tokens=self.cache_read_tokens,
            cache_creation_tokens=self.cache_creation_tokens,
            total_tokens=input_tokens + self.output_tokens,
            requests=1,
            model=self.model,
        )


def usage_from_message(message: Any, default_model: str | None = None) -> TokenUsage:
    generations = getattr(message, "generations", None)
    if generations:
        first = generations[0]
        generation = first[0] if isinstance(first, list) and first else first
        message = getattr(generation, "message", generation)
    usage = getattr(message, "usage_metadata", None)
    metadata = getattr(message, "response_metadata", None) or {}
    model = None
    if isinstance(metadata, dict):
        model = metadata.get("model_name") or metadata.get("model")
    return TokenUsage.from_anthropic_usage(usage, model=model or default_model)


@dataclass(slots=True)
class TurnUsage:
    thread_id: str
    turn_id: str
    main_llm: TokenUsage
    browser_llm: TokenUsage
    embedding: TokenUsage

    @classmethod
    def empty(
        cls,
        thread_id: str,
        turn_id: str,
        *,
        browser_model: str | None = None,
        embedding_model: str | None = None,
    ) -> TurnUsage:
        """A fresh turn; embedding has no usage API, so it is always estimated.

        Browser and embedding usage carry no model of their own, hence the
        defaults; the main model comes from what each request reported.
        """
        return cls(
            thread_id=thread_id,
            turn_id=turn_id,
            main_llm=TokenUsage(),
            browser_llm=TokenUsage(model=browser_model),
            embedding=TokenUsage(model=embedding_model, estimated=True),
        )

    def components(self) -> list[tuple[str, TokenUsage]]:
        return [
            ("main_llm", self.main_llm),
            ("browser_llm", self.browser_llm),
            ("embedding", self.embedding),
        ]

    def add_component(self, component: str, usage: TokenUsage) -> None:
        for name, target in self.components():
            if name == component:
                target.add(usage)
                return

    def total(self) -> TokenUsage:
        total = TokenUsage()
        for _, usage in self.components():
            total.add(usage)
        # The total spans several models; none of them names it.
        total.model = None
        return total

    def to_dict(self) -> dict[str, Any]:
        return {
            "thread_id": self.thread_id,
            "turn_id": self.turn_id,
            "main_llm": self.main_llm.to_dict(),
            "browser_llm": self.browser_llm.to_dict(),
            "embedding": self.embedding.to_dict(),
            "total": self.total().to_dict(),
            "embedding_estimated": self.embedding.estimated,
        }


def empty_components() -> dict[str, TokenUsage]:
    return {name: TokenUsage() for name in _COMPONENTS}
