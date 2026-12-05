from __future__ import annotations

from typing import Literal

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from app.service.memory_service import MemoryService

MemoryCommand = Literal["view", "create", "str_replace", "insert", "delete", "rename"]


class MemoryInput(BaseModel):
    command: MemoryCommand = Field(description="记忆操作类型")
    path: str = Field(
        default="",
        description="相对于记忆根目录的路径，例如 CORE.md 或 cases/2026-01.md；view 传空表示列出全部",
    )
    file_text: str | None = Field(default=None, description="create/insert 要写入的内容")
    old_str: str | None = Field(default=None, description="str_replace 要替换的原片段（必须唯一）")
    new_str: str | None = Field(default=None, description="str_replace 的新内容")
    insert_line: int | None = Field(
        default=None,
        description="insert 的插入位置：0 表示文件开头，n 表示第 n 行之后",
    )
    old_path: str | None = Field(default=None, description="rename 的原路径")


def build_memory_tool(memory: MemoryService) -> BaseTool:
    @tool(args_schema=MemoryInput)
    async def memory(
        command: MemoryCommand,
        path: str = "",
        file_text: str | None = None,
        old_str: str | None = None,
        new_str: str | None = None,
        insert_line: int | None = None,
        old_path: str | None = None,
    ) -> str:
        """读写长期记忆文件（跨会话保留）。

        适合保存：用户所在地域/法域、称呼、语言、常咨询领域、稳定的回答格式偏好、
        用户明确要求记住的案件背景。
        不适合保存：密码、验证码、身份证号、银行卡号等敏感凭证；未经用户同意，
        也不要保存第三方的敏感个人信息。CORE.md 用于精简的用户画像，其他主题写入单独文件。
        """
        if command == "view":
            return await memory.view(path)
        if command == "create":
            if file_text is None:
                raise ValueError("create 需要 file_text")
            return await memory.create(path, file_text)
        if command == "str_replace":
            if old_str is None or new_str is None:
                raise ValueError("str_replace 需要 old_str 和 new_str")
            return await memory.str_replace(path, old_str, new_str)
        if command == "insert":
            if insert_line is None or file_text is None:
                raise ValueError("insert 需要 insert_line 和 file_text")
            return await memory.insert(path, insert_line, file_text)
        if command == "delete":
            return await memory.delete(path)
        if command == "rename":
            if not old_path:
                raise ValueError("rename 需要 old_path")
            return await memory.rename(old_path, path)
        raise ValueError(f"未知命令：{command}")

    return memory