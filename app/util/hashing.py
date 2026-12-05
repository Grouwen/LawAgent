from __future__ import annotations

import hashlib


def sha256_hex(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def content_hash(text: str) -> str:
    return sha256_hex(text.strip())


def make_source_id(*parts: str, length: int = 8) -> str:
    """Stable, short citation ID derived from source identity/content."""
    raw = "\x1f".join(part or "" for part in parts)
    return f"S-{sha256_hex(raw)[:length]}"


def short_hash(value: str, length: int = 12) -> str:
    return sha256_hex(value)[:length]