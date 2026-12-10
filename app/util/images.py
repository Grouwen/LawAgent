from __future__ import annotations

import base64
import re
from pathlib import Path

from app.util.paths import resolve_under

# The marker appended to a user message text when the turn carries uploaded
# images. The checkpoint stores text-only messages; the marker lets the agent
# node re-expand the current turn into multimodal content at model-call time
# and lets the read_image tool fetch old images by id.
IMAGE_ID_PATTERN = r"[0-9a-f]{32}"
IMAGE_MARKER_RE = re.compile(rf"\s*\[图片[:：]\s*({IMAGE_ID_PATTERN})\]")

# Upload constraints. 5 MB matches the Anthropic API's per-image request limit.
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_IMAGES_PER_MESSAGE = 5

# Whitelist: the declared content type must match the actual magic bytes, so a
# renamed executable cannot pass as an image.
IMAGE_TYPES: dict[str, str] = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
}

_MAGIC: dict[str, tuple[bytes, ...]] = {
    "image/png": (b"\x89PNG\r\n\x1a\n",),
    "image/jpeg": (b"\xff\xd8\xff",),
    "image/gif": (b"GIF87a", b"GIF89a"),
}


def sniff_image_type(data: bytes) -> str | None:
    """Detect the real image type from magic bytes, or None if unrecognized."""
    for mime, signatures in _MAGIC.items():
        if any(data.startswith(signature) for signature in signatures):
            return mime
    # RIFF alone is not enough (WAV etc. share it): require the WEBP tag too.
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def content_type_for_suffix(suffix: str) -> str | None:
    suffix = suffix.lower()
    for mime, ext in IMAGE_TYPES.items():
        if suffix == ext:
            return mime
    return None


def find_image_ids(text: str) -> list[str]:
    """Image ids mentioned in a message's text markers, in order, deduplicated."""
    seen: list[str] = []
    for match in IMAGE_MARKER_RE.finditer(text):
        image_id = match.group(1)
        if image_id not in seen:
            seen.append(image_id)
    return seen


def strip_image_markers(text: str) -> str:
    return IMAGE_MARKER_RE.sub("", text).strip()


def image_path(uploads_dir: Path, image_id: str) -> Path:
    """Resolve an image id to its file under uploads_dir, refusing traversal."""
    if not re.fullmatch(IMAGE_ID_PATTERN, image_id):
        raise ValueError(f"非法的图片 ID：{image_id!r}")
    directory = Path(uploads_dir)
    for entry in directory.iterdir() if directory.is_dir() else ():
        if entry.is_file() and entry.stem == image_id:
            return resolve_under(directory, entry.name)
    raise FileNotFoundError(f"图片不存在：{image_id}")


def image_block(data: bytes, mime_type: str) -> dict:
    """A LangChain-standard base64 image content block (Anthropic-compatible)."""
    return {
        "type": "image",
        "base64": base64.b64encode(data).decode("ascii"),
        "mime_type": mime_type,
    }


async def load_image_blocks(uploads_dir: Path, image_ids: list[str]) -> list[dict]:
    """Read uploaded images as multimodal content blocks, in order.

    Missing or unreadable files become a text note instead of failing the
    whole model call — the model learns the image is gone rather than silently
    losing the reference.
    """
    import asyncio

    blocks: list[dict] = []
    for image_id in image_ids:
        try:
            path = image_path(uploads_dir, image_id)
            mime = content_type_for_suffix(path.suffix)
            if mime is None:
                raise ValueError(f"不支持的图片类型：{path.suffix}")
            data = await asyncio.to_thread(path.read_bytes)
            if len(data) > MAX_IMAGE_BYTES:
                raise ValueError("图片超过 5MB 上限")
            blocks.append(image_block(data, mime))
        except (ValueError, FileNotFoundError, OSError):
            blocks.append({"type": "text", "text": f"[图片 {image_id} 无法读取]"})
    return blocks
