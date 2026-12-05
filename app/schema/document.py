from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class Source:
    """A citable source exposed to the client as a citation target."""

    source_id: str
    title: str
    source_url: str
    doc_type: str = "other"
    source_site: str | None = None
    article_number: str | None = None
    authority: str | None = None
    publish_date: str | None = None
    effective_date: str | None = None
    status: str | None = None
    fetched_at: str | None = None
    quote: str | None = None
    score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TextChunk:
    index: int
    content: str
    article_number: str | None = None


@dataclass(slots=True)
class IngestOutcome:
    document_id: str
    status: str  # created | updated | unchanged
    chunk_count: int
    title: str
    source: Source | None = None
    embedding_tokens: int = 0
    embedding_requests: int = 0
    embedding_estimated: bool = False

    def summary(self) -> str:
        labels = {"created": "新增入库", "updated": "已更新并重建索引", "unchanged": "内容无变化"}
        return labels.get(self.status, self.status)


@dataclass(slots=True)
class BrowseResult:
    status: str
    text: str
    downloads: list[str] = field(default_factory=list)
    error: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    cost_usd: float | None = None
    duration_ms: int | None = None
    # How the run went and where its full step-by-step trace was saved (a path
    # relative to agent_space); empty when tracing itself failed.
    trace: dict[str, Any] = field(default_factory=dict)