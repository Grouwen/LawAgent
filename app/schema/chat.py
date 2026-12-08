from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field, field_validator

from app.util.images import IMAGE_ID_PATTERN, MAX_IMAGES_PER_MESSAGE

THREAD_ID_PATTERN = r"^[A-Za-z0-9_-]{1,128}$"


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20_000)
    thread_id: str | None = Field(default=None, pattern=THREAD_ID_PATTERN)
    user_id: str = Field(default="default", pattern=r"^[A-Za-z0-9_-]{1,64}$")
    # Ids returned by POST /upload. Only this turn's images are sent to the
    # model inline; history keeps the [图片: id] markers for read_image.
    images: list[str] = Field(default_factory=list, max_length=MAX_IMAGES_PER_MESSAGE)

    @field_validator("images")
    @classmethod
    def _validate_images(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in value:
            image_id = str(item).strip().lower()
            if not image_id:
                continue
            if not re.fullmatch(IMAGE_ID_PATTERN, image_id):
                raise ValueError(f"非法的图片 ID：{item!r}，请先调用 /upload 上传")
            if image_id not in cleaned:
                cleaned.append(image_id)
        if len(cleaned) > MAX_IMAGES_PER_MESSAGE:
            raise ValueError(f"每条消息最多携带 {MAX_IMAGES_PER_MESSAGE} 张图片")
        return cleaned


class ResumeRequest(BaseModel):
    thread_id: str = Field(pattern=THREAD_ID_PATTERN)
    # One combined answer, or one answer per question (when ask_user asked several).
    answer: str | list[str] = Field(description="用户回答：单个字符串，或按问题顺序排列的答案数组")
    interrupt_id: str | None = Field(default=None, max_length=64)

    @field_validator("answer")
    @classmethod
    def _validate_answer(cls, value: str | list[str]) -> str | list[str]:
        if isinstance(value, str):
            text = value.strip()
            if not text:
                raise ValueError("answer 不能为空")
            if len(text) > 10_000:
                raise ValueError("answer 过长（上限 10000 字符）")
            return text
        if not value:
            raise ValueError("answer 至少需要一个答案")
        cleaned: list[str] = []
        for item in value:
            text = str(item).strip()
            if not text:
                raise ValueError("answer 中的每一项都不能为空")
            if len(text) > 10_000:
                raise ValueError("answer 中的单项过长（上限 10000 字符）")
            cleaned.append(text)
        return cleaned


class ThreadMessage(BaseModel):
    role: str
    content: str
    tool_name: str | None = None
    tool_call_id: str | None = None
    message_id: str | None = None
    # Assistant answers only: the citation targets behind their [1][2] markers,
    # rebuilt from the tool artifacts in the checkpoint (same shape as the SSE
    # `citations` event). None for user and tool messages.
    sources: list[dict[str, Any]] | None = None
    # Assistant answers only: this turn's token usage, same shape as the SSE
    # `usage` event. None for user/tool messages and for turns with no answer.
    usage: dict[str, Any] | None = None


class ThreadStateResponse(BaseModel):
    thread_id: str
    messages: list[ThreadMessage]
    pending: dict | None = None
    next_nodes: list[str] = Field(default_factory=list)


class ThreadSummary(BaseModel):
    thread_id: str
    user_id: str | None = None
    title: str | None = None
    preview: str | None = None
    turns: int = 0
    pending: bool = False
    created_at: str | None = None
    updated_at: str | None = None


class ThreadListResponse(BaseModel):
    threads: list[ThreadSummary]
    total: int
    limit: int
    offset: int