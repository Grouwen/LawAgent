from __future__ import annotations

import logging

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from app.config.settings import Settings
from app.util.images import image_block, IMAGE_ID_PATTERN

logger = logging.getLogger(__name__)


class ReadImageInput(BaseModel):
    image_id: str = Field(
        description="要查看的图片 ID（32 位十六进制），来自历史消息中的 [图片: id] 标记",
    )


def build_read_image_tool(settings: Settings) -> BaseTool:
    @tool(args_schema=ReadImageInput, response_format="content_and_artifact")
    def read_image(image_id: str) -> tuple[list, None]:
        """查看用户之前上传的图片。

        历史消息里的 [图片: xxx] 标记只保留了图片地址；当需要回看旧图片的内容
        （如合同截图、证据照片、文书扫描件）时，用这个工具按 ID 读取。
        当前这一轮消息附带的图片已经直接可见，无需调用本工具。
        """
        image_id = str(image_id).strip().lower()
        import re

        if not re.fullmatch(IMAGE_ID_PATTERN, image_id):
            raise ValueError(f"非法的图片 ID：{image_id!r}")
        data, mime = _read(image_id)
        return (
            [
                {"type": "text", "text": f"图片 {image_id}（{mime}，{len(data)} bytes）："},
                image_block(data, mime),
            ],
            None,
        )

    def _read(image_id: str) -> tuple[bytes, str]:
        from app.service.upload_service import UploadService

        service = UploadService(settings.uploads_dir)
        return service.read_sync(image_id)

    return read_image
