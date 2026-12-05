from __future__ import annotations

import logging
import math
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from app.config.settings import Settings
from app.repository.document_repository import (
    ChunkRecord,
    DocumentRecord,
    DocumentRepository,
)
from app.schema.document import IngestOutcome, Source
from app.util.files import extract_text_from_file
from app.util.hashing import content_hash, make_source_id
from app.util.paths import detect_source_site, resolve_under
from app.util.text import extract_title_from_text, normalize_text, split_document_text, truncate
from app.util.time import format_date, format_datetime, parse_flexible_date, utc_now
from app.util.tokens import estimate_tokens_batch

logger = logging.getLogger(__name__)

_ALLOWED_DOC_TYPES = {"law", "case", "judgment", "other"}


class IngestService:
    def __init__(
        self,
        settings: Settings,
        repo: DocumentRepository,
        embeddings: Any,
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.embeddings = embeddings

    async def ingest_text(
        self,
        *,
        title: str,
        source_url: str,
        text: str,
        doc_type: str = "law",
        authority: str | None = None,
        publish_date: str | None = None,
        effective_date: str | None = None,
        status: str | None = None,
        source_site: str | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> IngestOutcome:
        return await self._ingest(
            title=title,
            source_url=source_url,
            text=text,
            doc_type=doc_type,
            authority=authority,
            publish_date=publish_date,
            effective_date=effective_date,
            status=status,
            source_site=source_site,
            raw_path=None,
            extra_metadata=extra_metadata,
        )

    async def ingest_file(
        self,
        *,
        file_path: str | Path,
        title: str,
        source_url: str,
        doc_type: str = "law",
        authority: str | None = None,
        publish_date: str | None = None,
        effective_date: str | None = None,
        status: str | None = None,
        source_site: str | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> IngestOutcome:
        path = resolve_under(self.settings.agent_space_dir, file_path)
        if not path.is_file():
            raise FileNotFoundError(f"文件不存在：{path}")
        text = await extract_text_from_file(path)
        relative = path.relative_to(self.settings.agent_space_dir).as_posix()
        return await self._ingest(
            title=title,
            source_url=source_url,
            text=text,
            doc_type=doc_type,
            authority=authority,
            publish_date=publish_date,
            effective_date=effective_date,
            status=status,
            source_site=source_site,
            raw_path=relative,
            extra_metadata=extra_metadata,
        )

    async def _ingest(
        self,
        *,
        title: str,
        source_url: str,
        text: str,
        doc_type: str,
        authority: str | None,
        publish_date: str | None,
        effective_date: str | None,
        status: str | None,
        source_site: str | None,
        raw_path: str | None,
        extra_metadata: dict[str, Any] | None,
    ) -> IngestOutcome:
        source_url = (source_url or "").strip()
        parsed = urlparse(source_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("source_url 必须是合法的 http(s) 原文链接，以保证可溯源")

        doc_type = (doc_type or "other").strip()
        if doc_type not in _ALLOWED_DOC_TYPES:
            raise ValueError(f"doc_type 必须是 {sorted(_ALLOWED_DOC_TYPES)} 之一")

        text = normalize_text(text)
        if len(text) < 10:
            raise ValueError("正文过短（少于 10 字），未入库")

        title = normalize_text(title or "").strip() or extract_title_from_text(text)
        source_site = (source_site or "").strip() or detect_source_site(source_url)

        published = self._parse_date(publish_date, "publish_date")
        effective = self._parse_date(effective_date, "effective_date")
        fetched_at = utc_now()
        digest = content_hash(text)
        metadata = {
            "doc_number": (extra_metadata or {}).get("doc_number"),
            "source_url": source_url,
            "content_length": len(text),
            "ingested_at": format_datetime(fetched_at),
            **(extra_metadata or {}),
        }

        existing = await self.repo.get_document_by_url(source_url)
        unchanged = bool(existing and existing["content_hash"] == digest)

        record = DocumentRecord(
            source_site=source_site,
            source_url=source_url,
            doc_type=doc_type,
            title=title,
            content_hash=digest,
            fetched_at=fetched_at,
            authority=(authority or "").strip() or None,
            publish_date=published,
            effective_date=effective,
            status=(status or "").strip() or None,
            raw_path=raw_path,
            metadata={key: value for key, value in metadata.items() if value is not None},
        )

        embedding_tokens = 0
        embedding_requests = 0

        if unchanged:
            document_id, status_value, chunk_count = await self.repo.upsert_document(record, [])
            logger.info("入库跳过向量化（内容未变化）：%s", title)
        else:
            chunks = split_document_text(
                text,
                doc_type=doc_type,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
                max_chunks=self.settings.max_chunks_per_document,
            )
            if not chunks:
                raise ValueError("切块结果为空，未入库")

            embedding_tokens = estimate_tokens_batch([chunk.content for chunk in chunks])
            embedding_requests = math.ceil(
                len(chunks) / max(1, self.settings.embedding_batch_size)
            )
            vectors = await self._embed([chunk.content for chunk in chunks])
            chunk_records = [
                ChunkRecord(
                    index=chunk.index,
                    content=chunk.content,
                    article_number=chunk.article_number,
                    content_hash=content_hash(chunk.content),
                    embedding=vector,
                    metadata={
                        "doc_type": doc_type,
                        "source_site": source_site,
                        "title": title,
                    },
                )
                for chunk, vector in zip(chunks, vectors, strict=True)
            ]
            document_id, status_value, chunk_count = await self.repo.upsert_document(
                record, chunk_records
            )

        source = Source(
            source_id=make_source_id(source_url, doc_type, title),
            title=title,
            source_url=source_url,
            doc_type=doc_type,
            source_site=source_site,
            authority=record.authority,
            publish_date=format_date(published),
            effective_date=format_date(effective),
            status=record.status,
            fetched_at=format_datetime(fetched_at),
            quote=truncate(text, 240, suffix="…"),
        )
        return IngestOutcome(
            document_id=document_id,
            status=status_value,
            chunk_count=chunk_count,
            title=title,
            source=source,
            embedding_tokens=embedding_tokens,
            embedding_requests=embedding_requests,
            embedding_estimated=bool(embedding_tokens),
        )

    @staticmethod
    def _parse_date(value: str | None, field_name: str) -> date | None:
        if value is None or str(value).strip() == "":
            return None
        parsed = parse_flexible_date(str(value))
        if parsed is None:
            raise ValueError(f"{field_name} 无法解析：{value!r}，请使用 YYYY-MM-DD")
        return parsed

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        batch_size = max(1, self.settings.embedding_batch_size)
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            try:
                batch_vectors = await self.embeddings.aembed_documents(batch)
            except Exception as exc:
                logger.exception("Embedding 调用失败")
                raise RuntimeError(
                    "Embedding 调用失败"
                    f"（model={self.settings.embedding_model}, "
                    f"base_url={self.settings.embedding_base_url}）：{exc}"
                ) from exc

            for vector in batch_vectors:
                if len(vector) != self.settings.embedding_dim:
                    raise RuntimeError(
                        f"Embedding 维度不一致：接口返回 {len(vector)}，"
                        f"配置为 {self.settings.embedding_dim}。请检查 EMBEDDING_MODEL / EMBEDDING_DIM。"
                    )
                if not all(math.isfinite(value) for value in vector):
                    raise RuntimeError("Embedding 返回了非有限数值，请检查 embedding 服务")
                vectors.append(vector)
        return vectors