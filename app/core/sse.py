from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator

from app.schema.sse import SSEEvent

logger = logging.getLogger(__name__)

SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def format_sse(item: SSEEvent) -> str:
    payload = (
        item.data
        if isinstance(item.data, str)
        else json.dumps(item.data, ensure_ascii=False, default=str)
    )
    return f"event: {item.event}\ndata: {payload}\n\n"


async def event_stream(
    events: AsyncIterator[SSEEvent],
    heartbeat_seconds: float = 15.0,
) -> AsyncIterator[str]:
    """Format SSE events and emit comment heartbeats during long tool calls."""
    iterator = events.__aiter__()
    pending: asyncio.Task | None = None
    try:
        while True:
            if pending is None:
                pending = asyncio.create_task(anext(iterator))
            done, _ = await asyncio.wait({pending}, timeout=heartbeat_seconds)
            if not done:
                yield ": ping\n\n"
                continue
            try:
                item = pending.result()
            except StopAsyncIteration:
                break
            pending = None
            yield format_sse(item)
    finally:
        if pending is not None and not pending.done():
            pending.cancel()
            try:
                await pending
            except (asyncio.CancelledError, StopAsyncIteration):
                pass
        close = getattr(iterator, "aclose", None)
        if close is not None:
            try:
                await close()
            except Exception:
                logger.debug("关闭 SSE 事件生成器时出错", exc_info=True)