from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.schema.chat import ChatRequest
from app.service.upload_service import UploadService
from app.util.images import (
    find_image_ids,
    image_block,
    image_path,
    sniff_image_type,
    strip_image_markers,
)

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"rest-of-image-data" * 10
JPEG_BYTES = b"\xff\xd8\xff\xe0" + b"jpeg-payload" * 10


# ---------- type sniffing ----------


def test_sniff_png() -> None:
    assert sniff_image_type(PNG_BYTES) == "image/png"


def test_sniff_jpeg() -> None:
    assert sniff_image_type(JPEG_BYTES) == "image/jpeg"


def test_sniff_webp_needs_full_signature() -> None:
    assert sniff_image_type(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == "image/webp"
    assert sniff_image_type(b"RIFF1234") is None


def test_sniff_rejects_non_images() -> None:
    assert sniff_image_type(b"<html>not an image</html>") is None
    assert sniff_image_type(b"") is None


# ---------- save ----------


async def test_save_validates_and_names_by_id(tmp_path: Path) -> None:
    service = UploadService(tmp_path)
    result = await service.save(PNG_BYTES, content_type="image/png", original_name="合同.png")
    assert len(result["image_id"]) == 32
    assert result["mime_type"] == "image/png"
    assert result["url"].endswith(result["image_id"])
    stored = tmp_path / f"{result['image_id']}.png"
    assert stored.read_bytes() == PNG_BYTES


async def test_save_rejects_mismatched_declared_type(tmp_path: Path) -> None:
    service = UploadService(tmp_path)
    with pytest.raises(ValueError, match="不一致"):
        await service.save(PNG_BYTES, content_type="image/jpeg")


async def test_save_rejects_oversize(tmp_path: Path) -> None:
    service = UploadService(tmp_path)
    with pytest.raises(ValueError, match="上限"):
        await service.save(b"x" * (5 * 1024 * 1024 + 1), content_type="image/png")


async def test_save_rejects_non_image_content(tmp_path: Path) -> None:
    service = UploadService(tmp_path)
    with pytest.raises(ValueError, match="无法识别"):
        await service.save(b"plain text", content_type="text/plain")


def test_read_sync_resolves_by_id(tmp_path: Path) -> None:
    service = UploadService(tmp_path)
    import asyncio

    result = asyncio.run(service.save(PNG_BYTES))
    data, mime = service.read_sync(result["image_id"])
    assert data == PNG_BYTES and mime == "image/png"


def test_read_sync_rejects_bad_ids(tmp_path: Path) -> None:
    service = UploadService(tmp_path)
    with pytest.raises(ValueError, match="非法"):
        service.read_sync("../../etc/passwd")
    with pytest.raises(FileNotFoundError):
        service.read_sync("a" * 32)


def test_image_path_stays_under_uploads(tmp_path: Path) -> None:
    (tmp_path / ("a" * 32 + ".png")).write_bytes(PNG_BYTES)
    path = image_path(tmp_path, "a" * 32)
    assert path.is_relative_to(tmp_path.resolve())


# ---------- message markers ----------


def test_find_and_strip_image_markers() -> None:
    text = "请看这张合同\n[图片: " + "b" * 32 + "]"
    assert find_image_ids(text) == ["b" * 32]
    assert strip_image_markers(text) == "请看这张合同"
    assert find_image_ids("没有图片的消息") == []


def test_find_image_ids_deduplicates() -> None:
    marker = "[图片: " + "c" * 32 + "]"
    assert find_image_ids(f"{marker}{marker}") == ["c" * 32]


# ---------- request schema ----------


def test_chat_request_accepts_image_ids() -> None:
    request = ChatRequest(message="帮我看", images=["d" * 32, "e" * 32])
    assert request.images == ["d" * 32, "e" * 32]


def test_chat_request_rejects_bad_image_ids() -> None:
    with pytest.raises(ValidationError, match="非法的图片"):
        ChatRequest(message="看图", images=["../etc/passwd"])


def test_chat_request_rejects_too_many_images() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(message="看图", images=[format(i, "032x") for i in range(6)])


# ---------- model-facing blocks ----------


def test_image_block_shape() -> None:
    block = image_block(PNG_BYTES, "image/png")
    assert block["type"] == "image"
    assert block["mime_type"] == "image/png"
    assert isinstance(block["base64"], str) and block["base64"]
