from __future__ import annotations

import logging
from datetime import timedelta
from typing import Any

from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from app.schema.usage import TokenUsage, TurnUsage, empty_components
from app.util.time import format_datetime, utc_now

logger = logging.getLogger(__name__)

_SUM_COLUMNS = """
                COALESCE(sum(input_tokens), 0)::int AS input_tokens,
                COALESCE(sum(output_tokens), 0)::int AS output_tokens,
                COALESCE(sum(cache_read_tokens), 0)::int AS cache_read_tokens,
                COALESCE(sum(cache_creation_tokens), 0)::int AS cache_creation_tokens,
                COALESCE(sum(total_tokens), 0)::int AS total_tokens,
                COALESCE(sum(requests), 0)::int AS requests,
                sum(cost_usd) AS cost_usd,
                bool_or(estimated) AS estimated"""


class UsageRepository:
    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool

    async def record_turn(
        self,
        usage: TurnUsage,
        phase: str = "completed",
        message_id: str | None = None,
    ) -> int:
        """Write one row per component that consumed something.

        A turn interrupted by ask_user is written twice (phase=interrupted, then
        the resumed remainder); both share the turn_id and add up when summed.
        When the turn finally has an answer, `message_id` links all of its rows
        to that assistant message — including the rows written before the
        question, which had no message to point at yet.
        """
        rows: list[tuple[Any, ...]] = []
        for component, item in usage.components():
            if item.total_tokens <= 0 and item.requests <= 0:
                continue
            rows.append(
                (
                    usage.thread_id,
                    usage.turn_id,
                    message_id,
                    component,
                    item.model,
                    item.input_tokens,
                    item.output_tokens,
                    item.cache_read_tokens,
                    item.cache_creation_tokens,
                    item.total_tokens,
                    item.requests,
                    item.duration_ms,
                    item.cost_usd,
                    item.estimated,
                    Jsonb({"phase": phase}),
                )
            )
        if not rows and message_id is None:
            return 0

        async with self._pool.connection() as conn, conn.transaction():
            if message_id is not None:
                await conn.execute(
                    """
                    UPDATE usage_events
                    SET message_id = %s
                    WHERE thread_id = %s AND turn_id = %s AND message_id IS NULL
                    """,
                    (message_id, usage.thread_id, usage.turn_id),
                )
            if rows:
                async with conn.cursor() as cursor:
                    await cursor.executemany(
                        """
                        INSERT INTO usage_events (
                            thread_id, turn_id, message_id, component, model,
                            input_tokens, output_tokens,
                            cache_read_tokens, cache_creation_tokens,
                            total_tokens, requests, duration_ms, cost_usd,
                            estimated, metadata
                        ) VALUES (
                            %s, %s, %s, %s, %s,
                            %s, %s,
                            %s, %s,
                            %s, %s, %s, %s,
                            %s, %s
                        )
                        """,
                        rows,
                    )
        logger.info(
            "记录 token 用量：thread=%s turn=%s phase=%s message=%s rows=%s total=%s",
            usage.thread_id,
            usage.turn_id,
            phase,
            message_id,
            len(rows),
            usage.total().total_tokens,
        )
        return len(rows)

    async def get_summary(
        self,
        thread_id: str | None = None,
        days: int | None = None,
    ) -> dict[str, Any]:
        """Aggregated usage across every thread, or one thread; `days` bounds it."""
        cutoff = utc_now() - timedelta(days=days) if days else None
        query = f"""
            SELECT
                component,
                model,
                {_SUM_COLUMNS},
                count(*)::int AS events
            FROM usage_events
            WHERE (%s::text IS NULL OR thread_id = %s)
              AND (%s::timestamptz IS NULL OR created_at >= %s)
            GROUP BY component, model
            ORDER BY component, model
        """
        params = (thread_id, thread_id, cutoff, cutoff)
        async with self._pool.connection() as conn:
            cursor = await conn.execute(query, params)
            rows = list(await cursor.fetchall())

        by_component = empty_components()
        models: dict[str, set[str | None]] = {name: set() for name in by_component}
        total = TokenUsage()
        by_model: list[dict[str, Any]] = []
        events = 0
        for row in rows:
            usage = TokenUsage.from_dict(row)
            by_component[row["component"]].add(usage)
            models[row["component"]].add(row.get("model"))
            total.add(usage)
            events += int(row["events"] or 0)
            by_model.append(
                {
                    "component": row["component"],
                    "model": row.get("model"),
                    "events": int(row["events"] or 0),
                    **usage.to_dict(),
                }
            )
        total.model = None
        # A component's totals span every model it ran on; name one only when
        # there is just one (the per-model split is in by_model).
        for name, seen in models.items():
            if len(seen) != 1:
                by_component[name].model = None

        return {
            "scope": "thread" if thread_id else "global",
            "thread_id": thread_id,
            "days": days,
            "since": format_datetime(cutoff),
            "total": total.to_dict(),
            "by_component": {name: usage.to_dict() for name, usage in by_component.items()},
            "by_model": by_model,
            "embedding_estimated": by_component["embedding"].estimated,
            "events": events,
        }

    async def get_message_usage(self, thread_id: str) -> dict[str, dict[str, Any]]:
        """Per-answer usage for one thread, keyed by assistant message_id.

        This is what the history endpoint attaches to each assistant message.
        Rows written before a turn had an answer (an ask_user interruption) carry
        no message_id until the resumed turn finishes, so a turn's whole usage
        appears under its final answer.
        """
        query = f"""
            SELECT
                message_id,
                turn_id,
                component,
                model,
                {_SUM_COLUMNS}
            FROM usage_events
            WHERE thread_id = %s AND message_id IS NOT NULL
            GROUP BY message_id, turn_id, component, model
        """
        async with self._pool.connection() as conn:
            cursor = await conn.execute(query, (thread_id,))
            rows = list(await cursor.fetchall())

        by_message: dict[str, dict[str, Any]] = {}
        for row in rows:
            message_id = str(row["message_id"])
            entry = by_message.setdefault(
                message_id,
                {
                    "turn_id": str(row["turn_id"]),
                    "components": empty_components(),
                },
            )
            entry["components"][row["component"]].add(TokenUsage.from_dict(row))

        result: dict[str, dict[str, Any]] = {}
        for message_id, entry in by_message.items():
            components = entry["components"]
            total = TokenUsage()
            for usage in components.values():
                total.add(usage)
            total.model = None
            result[message_id] = {
                "turn_id": entry["turn_id"],
                "main_llm": components["main_llm"].to_dict(),
                "browser_llm": components["browser_llm"].to_dict(),
                "embedding": components["embedding"].to_dict(),
                "total": total.to_dict(),
                "embedding_estimated": components["embedding"].estimated,
            }
        return result

    async def get_thread_usage(self, thread_id: str, limit: int = 50) -> dict[str, Any]:
        summary = await self.get_summary(thread_id=thread_id)
        query = f"""
            SELECT
                turn_id,
                max(message_id) AS message_id,
                component,
                model,
                {_SUM_COLUMNS},
                max(created_at) AS created_at
            FROM usage_events
            WHERE thread_id = %s
            GROUP BY turn_id, component, model
            ORDER BY max(created_at) DESC
        """
        async with self._pool.connection() as conn:
            cursor = await conn.execute(query, (thread_id,))
            rows = list(await cursor.fetchall())

        turns: dict[str, dict[str, Any]] = {}
        order: list[str] = []
        for row in rows:
            turn_id = str(row["turn_id"])
            if turn_id not in turns:
                turns[turn_id] = {
                    "turn_id": turn_id,
                    "message_id": row.get("message_id"),
                    "created_at": row["created_at"],
                    "components": empty_components(),
                }
                order.append(turn_id)
            usage = TokenUsage.from_dict(row)
            turns[turn_id]["components"][row["component"]].add(usage)
            if row["created_at"] and row["created_at"] > turns[turn_id]["created_at"]:
                turns[turn_id]["created_at"] = row["created_at"]

        turn_list: list[dict[str, Any]] = []
        for turn_id in order[: max(1, min(limit, 500))]:
            turn = turns[turn_id]
            components = turn["components"]
            total = TokenUsage()
            for usage in components.values():
                total.add(usage)
            total.model = None
            turn_list.append(
                {
                    "turn_id": turn_id,
                    "message_id": turn["message_id"],
                    "created_at": format_datetime(turn["created_at"]),
                    "components": {name: usage.to_dict() for name, usage in components.items()},
                    "total": total.to_dict(),
                }
            )

        return {
            "thread_id": thread_id,
            "total": summary["total"],
            "by_component": summary["by_component"],
            "by_model": summary["by_model"],
            "events": summary["events"],
            "turns": turn_list,
        }
