from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from app.util.time import format_datetime

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class DocumentRecord:
    source_site: str
    source_url: str
    doc_type: str
    title: str
    content_hash: str
    fetched_at: datetime
    authority: str | None = None
    publish_date: date | None = None
    effective_date: date | None = None
    status: str | None = None
    raw_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ChunkRecord:
    index: int
    content: str
    content_hash: str
    embedding: list[float]
    article_number: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _vector_literal(values: list[float]) -> str:
    return "[" + ",".join(f"{value:.8f}" for value in values) + "]"


class DocumentRepository:
    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool

    async def get_document_by_url(self, source_url: str) -> dict[str, Any] | None:
        async with self._pool.connection() as conn:
            cursor = await conn.execute(
                """
                SELECT id, source_url, doc_type, title, content_hash, fetched_at
                FROM legal_documents
                WHERE source_url = %s
                """,
                (source_url,),
            )
            return await cursor.fetchone()

    async def upsert_document(
        self,
        document: DocumentRecord,
        chunks: list[ChunkRecord],
    ) -> tuple[str, str, int]:
        """Insert or replace a document. Returns (document_id, status, chunk_count)."""
        async with self._pool.connection() as conn, conn.transaction():
            cursor = await conn.execute(
                "SELECT id, content_hash FROM legal_documents WHERE source_url = %s FOR UPDATE",
                (document.source_url,),
            )
            existing = await cursor.fetchone()

            if existing and existing["content_hash"] == document.content_hash:
                await conn.execute(
                    """
                        UPDATE legal_documents
                        SET source_site = %s,
                            doc_type = %s,
                            title = %s,
                            authority = %s,
                            publish_date = %s,
                            effective_date = %s,
                            status = %s,
                            fetched_at = %s,
                            raw_path = COALESCE(%s, raw_path),
                            metadata = %s,
                            updated_at = now()
                        WHERE id = %s
                        """,
                    (
                        document.source_site,
                        document.doc_type,
                        document.title,
                        document.authority,
                        document.publish_date,
                        document.effective_date,
                        document.status,
                        document.fetched_at,
                        document.raw_path,
                        Jsonb(document.metadata),
                        existing["id"],
                    ),
                )
                count_cursor = await conn.execute(
                    "SELECT count(*)::int AS count FROM legal_chunks WHERE document_id = %s",
                    (existing["id"],),
                )
                count_row = await count_cursor.fetchone()
                logger.info(
                    "文档内容未变化，仅刷新抓取时间：%s（%s）",
                    document.title,
                    document.source_url,
                )
                return str(existing["id"]), "unchanged", int(count_row["count"] or 0)

            if existing:
                document_id = existing["id"]
                status = "updated"
                await conn.execute(
                    """
                        UPDATE legal_documents
                        SET source_site = %s,
                            doc_type = %s,
                            title = %s,
                            authority = %s,
                            publish_date = %s,
                            effective_date = %s,
                            status = %s,
                            fetched_at = %s,
                            content_hash = %s,
                            raw_path = %s,
                            metadata = %s,
                            updated_at = now()
                        WHERE id = %s
                        """,
                    (
                        document.source_site,
                        document.doc_type,
                        document.title,
                        document.authority,
                        document.publish_date,
                        document.effective_date,
                        document.status,
                        document.fetched_at,
                        document.content_hash,
                        document.raw_path,
                        Jsonb(document.metadata),
                        document_id,
                    ),
                )
                await conn.execute(
                    "DELETE FROM legal_chunks WHERE document_id = %s",
                    (document_id,),
                )
            else:
                status = "created"
                insert_cursor = await conn.execute(
                    """
                        INSERT INTO legal_documents (
                            source_site, source_url, doc_type, title, authority,
                            publish_date, effective_date, status, fetched_at,
                            content_hash, raw_path, metadata
                        ) VALUES (
                            %s, %s, %s, %s, %s,
                            %s, %s, %s, %s,
                            %s, %s, %s
                        )
                        RETURNING id
                        """,
                    (
                        document.source_site,
                        document.source_url,
                        document.doc_type,
                        document.title,
                        document.authority,
                        document.publish_date,
                        document.effective_date,
                        document.status,
                        document.fetched_at,
                        document.content_hash,
                        document.raw_path,
                        Jsonb(document.metadata),
                    ),
                )
                insert_row = await insert_cursor.fetchone()
                document_id = insert_row["id"]

            if chunks:
                async with conn.cursor() as cursor:
                    await cursor.executemany(
                        """
                        INSERT INTO legal_chunks (
                            document_id, chunk_index, content, article_number,
                            content_hash, embedding, metadata
                        ) VALUES (%s, %s, %s, %s, %s, %s::vector, %s)
                        """,
                        [
                            (
                                document_id,
                                chunk.index,
                                chunk.content,
                                chunk.article_number,
                                chunk.content_hash,
                                _vector_literal(chunk.embedding),
                                Jsonb(chunk.metadata),
                            )
                            for chunk in chunks
                        ],
                    )

            logger.info(
                "文档入库完成：%s，状态=%s，切块=%s，URL=%s",
                document.title,
                status,
                len(chunks),
                document.source_url,
            )
            return str(document_id), status, len(chunks)

    async def vector_search(
        self,
        doc_type: str | None,
        embedding: list[float],
        top_k: int,
        score_threshold: float,
    ) -> list[dict[str, Any]]:
        where = "WHERE d.doc_type = %s" if doc_type else ""
        params: list[Any] = [_vector_literal(embedding)]
        if doc_type:
            params.append(doc_type)
        params.extend([score_threshold, top_k])

        query = f"""
            WITH ranked AS (
                SELECT
                    c.id AS chunk_id,
                    c.content,
                    c.article_number,
                    c.chunk_index,
                    c.metadata AS chunk_metadata,
                    d.id AS document_id,
                    d.title,
                    d.doc_type,
                    d.source_site,
                    d.source_url,
                    d.authority,
                    d.publish_date,
                    d.effective_date,
                    d.status,
                    d.fetched_at,
                    1 - (c.embedding <=> %s::vector) AS score
                FROM legal_chunks c
                JOIN legal_documents d ON d.id = c.document_id
                {where}
            )
            SELECT *
            FROM ranked
            WHERE score >= %s
            ORDER BY score DESC
            LIMIT %s
        """
        async with self._pool.connection() as conn:
            cursor = await conn.execute(query, params)
            return list(await cursor.fetchall())

    async def stats(self) -> dict[str, Any]:
        async with self._pool.connection() as conn:
            cursor = await conn.execute(
                """
                SELECT
                    count(*)::int AS documents,
                    max(fetched_at) AS last_fetched
                FROM legal_documents
                """
            )
            documents = await cursor.fetchone()

            cursor = await conn.execute("SELECT count(*)::int AS chunks FROM legal_chunks")
            chunks = await cursor.fetchone()

            cursor = await conn.execute(
                """
                SELECT doc_type, count(*)::int AS count
                FROM legal_documents
                GROUP BY doc_type
                ORDER BY doc_type
                """
            )
            by_type = {row["doc_type"]: row["count"] for row in await cursor.fetchall()}

        return {
            "documents": int(documents["documents"] or 0),
            "chunks": int(chunks["chunks"] or 0),
            "last_fetched": format_datetime(documents["last_fetched"]),
            "by_type": by_type,
        }