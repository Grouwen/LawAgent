from __future__ import annotations

import logging
import uuid
from pathlib import Path

from app.util.files import write_bytes_async
from app.util.images import (
    IMAGE_TYPES,
    MAX_IMAGE_BYTES,
    content_type_for_suffix,
    image_path,
    sniff_image_type,
)

logger = logging.getLogger(__name__)


class UploadService:
    """Stores user-uploaded chat images under agent_space/uploads.

    Files are named ``{image_id}.{ext}`` and never deleted: the agent may need
    to look at an old image again via the read_image tool.
    """

    def __init__(self, uploads_dir: Path) -> None:
        self.uploads_dir = uploads_dir
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

    async def save(
        self,
        data: bytes,
        content_type: str | None = None,
        original_name: str | None = None,
    ) -> dict:
        """Validate and persist one uploaded image, returning its id and URL."""
        if not data:
            raise ValueError("上传内容为空")
        if len(data) > MAX_IMAGE_BYTES:
            raise ValueError(f"图片超过上限 {MAX_IMAGE_BYTES} bytes（5MB）")

        mime = sniff_image_type(data)
        if mime is None:
            raise ValueError(
                "无法识别的图片格式（仅支持 PNG / JPEG / WebP / GIF，"
                "且文件内容必须与格式一致）"
            )
        if content_type:
            declared = content_type.split(";")[0].strip().lower()
            if declared and declared not in ("application/octet-stream",) and declared != mime:
                raise ValueError(f"声明类型 {declared} 与实际内容 {mime} 不一致")

        image_id = uuid.uuid4().hex
        suffix = IMAGE_TYPES[mime]
        target = self.uploads_dir / f"{image_id}{suffix}"
        await write_bytes_async(target, data)
        logger.info(
            "图片已保存：id=%s mime=%s size=%s name=%s",
            image_id,
            mime,
            len(data),
            original_name or "-",
        )
        return {
            "image_id": image_id,
            "url": f"/api/v1/uploads/{image_id}",
            "mime_type": mime,
            "size": len(data),
            "filename": original_name or f"{image_id}{suffix}",
        }

    def read_sync(self, image_id: str) -> tuple[bytes, str]:
        """Read one stored image for the model; raises if missing or foreign."""
        path = image_path(self.uploads_dir, image_id)
        mime = content_type_for_suffix(path.suffix)
        if mime is None:
            raise ValueError(f"不支持的图片类型：{path.suffix}")
        data = path.read_bytes()
        if len(data) > MAX_IMAGE_BYTES:
            raise ValueError("图片超过 5MB 上限")
        return data, mime
