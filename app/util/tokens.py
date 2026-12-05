from __future__ import annotations

import asyncio
import logging
import math
import threading
from typing import Any

logger = logging.getLogger(__name__)

# CJK-heavy legal text, used only when the tokenizer table is unavailable.
_FALLBACK_CHARS_PER_TOKEN = 1.5
_PRELOAD_TIMEOUT_SECONDS = 15.0

_lock = threading.Lock()
_encoding: Any | None = None
_failed = False


def _load_encoding() -> Any:
    """cl100k_base, or None while unavailable (missing package or failed download).

    tiktoken downloads its table on first use (about 13 s here, unbounded on a
    bad network). Only one thread loads at a time and nobody waits for it: a
    caller that finds the download in flight gets None and estimates by length.
    A failed load is not retried, so a dead host cannot stall every request.
    """
    global _encoding, _failed
    if _encoding is not None or _failed:
        return _encoding
    if not _lock.acquire(blocking=False):
        return None
    try:
        import tiktoken

        _encoding = tiktoken.get_encoding("cl100k_base")
    except Exception:
        _failed = True
        logger.warning("tiktoken 编码表不可用，embedding token 将按字符数估算", exc_info=True)
    finally:
        _lock.release()
    return _encoding


async def preload_encoding(timeout: float = _PRELOAD_TIMEOUT_SECONDS) -> bool:
    """Load the table at startup so no request pays for the download."""
    try:
        return await asyncio.wait_for(asyncio.to_thread(_load_encoding), timeout)
    except TimeoutError:
        logger.warning("tiktoken 编码表加载超过 %ss，估算暂按字符数进行", timeout)
        return False


def tokenizer_name() -> str:
    if _load_encoding() is not None:
        return "tiktoken/cl100k_base"
    return f"chars/{_FALLBACK_CHARS_PER_TOKEN}"


def estimate_tokens(text: str | None) -> int:
    """Rough token count for embedding accounting (always labeled estimated)."""
    if not text:
        return 0
    encoding = _load_encoding()
    if encoding is not None:
        try:
            return len(encoding.encode(text, disallowed_special=()))
        except Exception:
            logger.debug("tiktoken 编码失败，改用字符数估算", exc_info=True)
    return max(1, math.ceil(len(text) / _FALLBACK_CHARS_PER_TOKEN))


def estimate_tokens_batch(texts: list[str]) -> int:
    return sum(estimate_tokens(text) for text in texts)
