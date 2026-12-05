from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.config.settings import Settings

logger = logging.getLogger(__name__)


def _schema_sql(embedding_dim: int) -> str:
    return f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS legal_documents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_site TEXT NOT NULL,
    source_url TEXT NOT NULL UNIQUE,
    doc_type TEXT NOT NULL CHECK (doc_type IN ('law', 'case', 'judgment', 'other')),
    title TEXT NOT NULL,
    authority TEXT,
    publish_date DATE,
    effective_date DATE,
    status TEXT,
    fetched_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    content_hash TEXT NOT NULL,
    raw_path TEXT,
    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS legal_chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID NOT NULL REFERENCES legal_documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    article_number TEXT,
    content_hash TEXT NOT NULL,
    embedding vector({embedding_dim}) NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_legal_documents_doc_type ON legal_documents (doc_type);
CREATE INDEX IF NOT EXISTS idx_legal_documents_source_site ON legal_documents (source_site);
CREATE INDEX IF NOT EXISTS idx_legal_documents_metadata ON legal_documents USING gin (metadata);
CREATE INDEX IF NOT EXISTS idx_legal_chunks_document_id ON legal_chunks (document_id);
CREATE INDEX IF NOT EXISTS idx_legal_chunks_article ON legal_chunks (article_number);
CREATE INDEX IF NOT EXISTS idx_legal_chunks_embedding
    ON legal_chunks USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS usage_events (
    id BIGSERIAL PRIMARY KEY,
    thread_id TEXT NOT NULL,
    turn_id TEXT NOT NULL,
    message_id TEXT,
    component TEXT NOT NULL CHECK (component IN ('main_llm', 'browser_llm', 'embedding')),
    model TEXT,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
    cache_creation_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    requests INTEGER NOT NULL DEFAULT 0,
    duration_ms INTEGER,
    cost_usd NUMERIC(12, 6),
    estimated BOOLEAN NOT NULL DEFAULT FALSE,
    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_usage_events_thread_created
    ON usage_events (thread_id, created_at);
CREATE INDEX IF NOT EXISTS idx_usage_events_component_created
    ON usage_events (component, created_at);
CREATE INDEX IF NOT EXISTS idx_usage_events_turn ON usage_events (turn_id);

-- Existing databases predate the message link: add it without touching rows.
ALTER TABLE usage_events ADD COLUMN IF NOT EXISTS message_id TEXT;
CREATE INDEX IF NOT EXISTS idx_usage_events_message
    ON usage_events (thread_id, message_id);

CREATE TABLE IF NOT EXISTS chat_threads (
    thread_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL DEFAULT 'default',
    title TEXT,
    preview TEXT,
    turns INTEGER NOT NULL DEFAULT 0,
    pending BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_chat_threads_updated
    ON chat_threads (updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_chat_threads_user_updated
    ON chat_threads (user_id, updated_at DESC);
"""


class Database:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.pool: AsyncConnectionPool | None = None

    async def connect(self) -> None:
        pool = AsyncConnectionPool(
            conninfo=self._settings.database_url,
            min_size=self._settings.db_min_pool,
            max_size=self._settings.db_max_pool,
            open=False,
            kwargs={"autocommit": True, "row_factory": dict_row},
        )
        await pool.open(wait=True, timeout=30)
        self.pool = pool
        try:
            await self._check_embedding_dimension()
            await self._init_schema()
        except Exception:
            await self.close()
            raise

    async def close(self) -> None:
        if self.pool is not None:
            await self.pool.close()
            self.pool = None

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[Any]:
        if self.pool is None:
            raise RuntimeError("数据库连接池尚未初始化")
        async with self.pool.connection() as conn:
            yield conn

    async def _init_schema(self) -> None:
        if self.pool is None:
            raise RuntimeError("数据库连接池尚未初始化")
        statements = [
            statement.strip()
            for statement in _schema_sql(self._settings.embedding_dim).split(";")
            if statement.strip()
        ]
        async with self.pool.connection() as conn, conn.transaction():
            for statement in statements:
                await conn.execute(statement)
        logger.info("数据库表结构已就绪（vector dimension=%s）", self._settings.embedding_dim)

    async def _check_embedding_dimension(self) -> None:
        if self.pool is None:
            return
        async with self.pool.connection() as conn:
            cursor = await conn.execute(
                """
                SELECT format_type(a.atttypid, a.atttypmod) AS column_type
                FROM pg_attribute a
                JOIN pg_class c ON c.oid = a.attrelid
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE c.relname = 'legal_chunks'
                  AND a.attname = 'embedding'
                  AND n.nspname = current_schema()
                """
            )
            row = await cursor.fetchone()
        if not row:
            return

        expected = f"vector({self._settings.embedding_dim})"
        actual = row["column_type"]
        if actual != expected:
            raise RuntimeError(
                f"向量维度不匹配：数据库列为 {actual}，配置为 {expected}。"
                "请恢复原 EMBEDDING_DIM，或在确认后重建 legal_chunks 表/向量索引。"
            )

    async def health(self) -> dict[str, Any]:
        if self.pool is None:
            return {"ok": False, "error": "数据库连接池未初始化"}
        try:
            async with self.pool.connection() as conn:
                cursor = await conn.execute("SELECT 1 AS ok")
                await cursor.fetchone()
            return {"ok": True}
        except Exception as exc:  # noqa: BLE001 - health probe reports the failure
            return {"ok": False, "error": str(exc)}