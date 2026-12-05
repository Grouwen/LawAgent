from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from typing import Any

from langchain_core.documents import Document

logger = logging.getLogger(__name__)

_MARKER_RE = re.compile(r"(?:\[|【)\s*([Ss]-[0-9a-fA-F]{6,12})\s*(?:\]|】)")
_PARTIAL_RE = re.compile(r"(?:\[|【)\s*[Ss]-[0-9a-fA-F]{0,11}$")
_SOURCE_ID_RE = re.compile(r"^[Ss]-[0-9a-fA-F]{6,12}$")

_SOURCE_FIELDS = (
    "source_id",
    "title",
    "source_url",
    "doc_type",
    "source_site",
    "article_number",
    "authority",
    "publish_date",
    "effective_date",
    "status",
    "fetched_at",
    "quote",
    "score",
)


def canonical_source_id(value: str) -> str:
    value = value.strip()
    return f"S-{value[2:].lower()}"


def normalize_source(record: dict[str, Any]) -> dict[str, Any] | None:
    source_id = str(record.get("source_id") or "").strip()
    if not _SOURCE_ID_RE.match(source_id):
        return None
    normalized: dict[str, Any] = {}
    for key in _SOURCE_FIELDS:
        value = record.get(key)
        if key == "quote" and isinstance(value, str) and len(value) > 300:
            value = value[:300].rstrip() + "…"
        normalized[key] = value
    normalized["source_id"] = canonical_source_id(source_id)
    normalized["title"] = str(normalized.get("title") or "未命名来源")
    normalized["source_url"] = str(normalized.get("source_url") or "")
    normalized["doc_type"] = str(normalized.get("doc_type") or "other")
    return normalized


def _source_records(records: Iterable[Any]) -> list[dict[str, Any]]:
    """Source dicts from whatever a tool artifact holds.

    Retrieval tools return `Document` objects while streaming, but a checkpoint
    stores them as `{"metadata": {...}, "page_content": ...}` dicts. Both carry
    the source fields under `metadata`; browse/ingest return flat source dicts.
    """
    sources: list[dict[str, Any]] = []
    for record in records:
        if isinstance(record, Document):
            metadata = record.metadata
        elif (
            isinstance(record, dict)
            and isinstance(record.get("metadata"), dict)
            and "page_content" in record
        ):
            metadata = record["metadata"]
        elif isinstance(record, dict):
            sources.append(record)
            continue
        else:
            continue
        if isinstance(metadata, dict) and not metadata.get("no_result"):
            sources.append(metadata)
    return sources


class SourceRegistry:
    def __init__(self) -> None:
        self.sources: dict[str, dict[str, Any]] = {}

    def add_many(self, records: Iterable[dict[str, Any]]) -> int:
        added = 0
        for record in records:
            source = normalize_source(record)
            if source is None:
                continue
            if source["source_id"] not in self.sources:
                self.sources[source["source_id"]] = source
                added += 1
        self.prune()
        return added

    def prune(self, max_sources: int = 500) -> None:
        while len(self.sources) > max_sources:
            oldest = next(iter(self.sources))
            self.sources.pop(oldest, None)

    def add_artifact(self, artifact: Any) -> int:
        if artifact is None:
            return 0
        if isinstance(artifact, list):
            return self.add_many(_source_records(artifact))
        if isinstance(artifact, dict):
            records = artifact.get("sources") or []
            if isinstance(records, list):
                return self.add_many(_source_records(records))
        return 0

    def get(self, source_id: str) -> dict[str, Any] | None:
        return self.sources.get(canonical_source_id(source_id))

    def citations_for(self, used_ids: list[str]) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for index, source_id in enumerate(used_ids, start=1):
            source = self.get(source_id)
            if source is None:
                continue
            item = dict(source)
            item["index"] = index
            item["marker"] = f"[{index}]"
            result.append(item)
        return result


class CitationStream:
    """Rewrites stable source IDs into per-answer numeric citations while streaming."""

    def __init__(self, registry: SourceRegistry) -> None:
        self.registry = registry
        self.buffer = ""
        self.used_ids: list[str] = []
        self.number_by_id: dict[str, int] = {}
        self._unknown: set[str] = set()

    def _replace_marker(self, match: re.Match[str]) -> str:
        source_id = canonical_source_id(match.group(1))
        if self.registry.get(source_id) is None:
            if source_id not in self._unknown:
                logger.warning("模型引用了未知来源标记：%s", source_id)
                self._unknown.add(source_id)
            return "[来源未核]"
        number = self.number_by_id.get(source_id)
        if number is None:
            number = len(self.used_ids) + 1
            self.number_by_id[source_id] = number
            self.used_ids.append(source_id)
        return f"[{number}]"

    def _process(self, final: bool) -> str:
        buffer = self.buffer
        if not buffer:
            return ""
        output: list[str] = []
        position = 0
        for match in _MARKER_RE.finditer(buffer):
            output.append(buffer[position : match.start()])
            output.append(self._replace_marker(match))
            position = match.end()

        tail = buffer[position:]
        if final:
            output.append(tail)
            self.buffer = ""
        else:
            partial = _PARTIAL_RE.search(tail)
            if partial:
                output.append(tail[: partial.start()])
                self.buffer = tail[partial.start() :]
            else:
                output.append(tail)
                self.buffer = ""
        return "".join(output)

    def feed(self, text: str) -> str:
        if not text:
            return ""
        self.buffer += text
        return self._process(final=False)

    def flush(self) -> str:
        return self._process(final=True)