from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from psycopg_pool import AsyncConnectionPool

from app.util.time import utc_now

logger = logging.getLogger(__name__)

# UUIDv6 (the checkpoint id format) counts 100 ns ticks from the Gregorian epoch.
_GREGORIAN_EPOCH = datetime(1582, 10, 15, tzinfo=UTC)
_SYNC_BATCH = 200


def checkpoint_datetime(checkpoint_id: str | None) -> datetime | None:
    """When a checkpoint was written, read from its time-ordered UUIDv6 id.

    The checkpoint tables keep no timestamps; the id is what orders them. None
    when the id is not a UUIDv6 (older ids were UUIDv4).
    """
    if not checkpoint_id:
        return None
    try:
        value = uuid.UUID(str(checkpoint_id))
    except (ValueError, AttributeError, TypeError):
        return None
    if value.version != 6:
        return None
    raw = value.int
    high = raw >> 80  # the top 48 bits of the 60-bit timestamp
    low = (raw >> 64) & 0x0FFF  # the remaining 12, below the version nibble
    ticks = (high << 12) | low
    try:
        return _GREGORIAN_EPOCH + timedelta(microseconds=ticks / 10)
    except OverflowError:
        return None


class ThreadRepository:
    """Catalogue of chat threads for the conversation list.

    The checkpoint tables know every thread but carry neither titles nor
    timestamps. This table keeps what a list needs, updated as turns run; threads
    from before it existed are adopted from the checkpoints on first listing.
    """

    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool

    async def start_turn(self, thread_id: str, user_id: str, title: str | None) -> None:
        """A new user turn: count it, fill the title once, clear a stale pending."""
        async with self._pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO chat_threads (thread_id, user_id, title, turns)
                VALUES (%s, %s, %s, 1)
                ON CONFLICT (thread_id) DO UPDATE SET
                    user_id = EXCLUDED.user_id,
                    title = COALESCE(chat_threads.title, EXCLUDED.title),
                    turns = chat_threads.turns + 1,
                    pending = FALSE,
                    updated_at = now()
                """,
                (thread_id, user_id, title),
            )

    async def finish_turn(
        self,
        thread_id: str,
        preview: str | None = None,
        pending: bool = False,
    ) -> None:
        """A turn stopped (answered, interrupted or failed): refresh the preview."""
        async with self._pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO chat_threads (thread_id, preview, pending)
                VALUES (%s, %s, %s)
                ON CONFLICT (thread_id) DO UPDATE SET
                    preview = COALESCE(EXCLUDED.preview, chat_threads.preview),
                    pending = EXCLUDED.pending,
                    updated_at = now()
                """,
                (thread_id, preview, pending),
            )

    async def list_threads(
        self,
        limit: int = 50,
        offset: int = 0,
        user_id: str | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        params: tuple[Any, ...] = (user_id, user_id)
        async with self._pool.connection() as conn:
            cursor = await conn.execute(
                """
                SELECT thread_id, user_id, title, preview, turns, pending,
                       created_at, updated_at
                FROM chat_threads
                WHERE (%s::text IS NULL OR user_id = %s)
                ORDER BY updated_at DESC, thread_id DESC
                LIMIT %s OFFSET %s
                """,
                (*params, max(1, min(limit, 200)), max(0, offset)),
            )
            rows = [dict(row) for row in await cursor.fetchall()]
            cursor = await conn.execute(
                """
                SELECT count(*)::int AS total
                FROM chat_threads
                WHERE (%s::text IS NULL OR user_id = %s)
                """,
                params,
            )
            row = await cursor.fetchone()
        return rows, int((row or {}).get("total") or 0)

    async def update_details(
        self,
        thread_id: str,
        *,
        title: str,
        preview: str | None,
        turns: int,
        pending: bool,
    ) -> None:
        """Fill in a thread adopted from the checkpoints (its row had no title).

        `updated_at` is left as the adopted checkpoint time, so the list keeps
        its real order.
        """
        async with self._pool.connection() as conn:
            await conn.execute(
                """
                UPDATE chat_threads
                SET title = %s, preview = %s, turns = %s, pending = %s
                WHERE thread_id = %s AND title IS NULL
                """,
                (title, preview, turns, pending, thread_id),
            )

    async def delete(self, thread_id: str) -> None:
        async with self._pool.connection() as conn:
            await conn.execute("DELETE FROM chat_threads WHERE thread_id = %s", (thread_id,))

    async def sync_from_checkpoints(self, limit: int = _SYNC_BATCH) -> int:
        """Adopt threads that exist only in the checkpoint tables.

        Their order comes from the time-ordered checkpoint id. Only ids are read
        here; title and preview are derived from the state when the thread is
        actually listed.
        """
        async with self._pool.connection() as conn:
            cursor = await conn.execute(
                """
                SELECT c.thread_id, max(c.checkpoint_id) AS last_checkpoint
                FROM checkpoints c
                WHERE c.checkpoint_ns = ''
                  AND NOT EXISTS (
                      SELECT 1 FROM chat_threads t WHERE t.thread_id = c.thread_id
                  )
                GROUP BY c.thread_id
                ORDER BY max(c.checkpoint_id) DESC
                LIMIT %s
                """,
                (max(1, limit),),
            )
            rows = await cursor.fetchall()
            if not rows:
                return 0

            values: list[tuple[str, datetime, datetime]] = []
            for row in rows:
                written = checkpoint_datetime(row["last_checkpoint"]) or utc_now()
                values.append((row["thread_id"], written, written))
            async with conn.cursor() as cursor:
                await cursor.executemany(
                    """
                    INSERT INTO chat_threads (thread_id, created_at, updated_at)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (thread_id) DO NOTHING
                    """,
                    values,
                )
        logger.info("会话目录：从 checkpoint 采纳 %s 个会话", len(values))
        return len(values)