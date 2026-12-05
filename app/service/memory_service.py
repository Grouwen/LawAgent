from __future__ import annotations

import asyncio
import logging
import shutil
from pathlib import Path

import aiofiles

from app.util.paths import resolve_under
from app.util.text import truncate

logger = logging.getLogger(__name__)

_CORE_TEMPLATE = """# 用户核心记忆

（暂无长期记忆）

<!--
记录跨会话稳定的信息：称呼、语言、所在地区/法域、职业、常咨询领域、回答格式偏好。
不要记录密码、验证码、身份证号、银行卡号等敏感凭证。
-->
"""


class MemoryService:
    """Claude-style file memory scoped to agent_space/memories."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()

    @property
    def core_path(self) -> Path:
        return self.root / "CORE.md"

    async def ensure_core(self) -> None:
        if not self.core_path.exists():
            async with aiofiles.open(self.core_path, "w", encoding="utf-8", newline="\n") as handle:
                await handle.write(_CORE_TEMPLATE)

    async def read_core(self, limit: int = 4000) -> str:
        if not self.core_path.exists():
            return ""
        async with aiofiles.open(self.core_path, "r", encoding="utf-8", errors="replace") as handle:
            content = await handle.read()
        return truncate(content.strip(), limit, suffix="\n…（核心记忆已截断）")

    def _normalize(self, raw: str) -> str:
        value = (raw or "").strip().replace("\\", "/")
        if value.startswith("/memories/"):
            value = value[len("/memories/") :]
        elif value.startswith("memories/"):
            value = value[len("memories/") :]
        value = value.lstrip("/")
        return value

    def _resolve(self, raw: str, *, allow_root: bool = False) -> Path:
        normalized = self._normalize(raw)
        if normalized in {"", "."}:
            if allow_root:
                return self.root
            raise ValueError("请指定记忆文件路径")
        return resolve_under(self.root, normalized)

    @staticmethod
    def _relative(path: Path, root: Path) -> str:
        return path.relative_to(root).as_posix()

    def _tree(self) -> str:
        lines: list[str] = []
        for path in sorted(self.root.rglob("*")):
            if path.is_dir():
                continue
            relative = self._relative(path, self.root)
            lines.append(f"- {relative} ({path.stat().st_size} bytes)")
            if len(lines) >= 200:
                lines.append("- …（文件过多，仅显示前 200 个）")
                break
        return "\n".join(lines) if lines else "（记忆目录为空）"

    async def view(self, path: str = "") -> str:
        target = self._resolve(path, allow_root=True)
        if target == self.root or target.is_dir():
            if target != self.root:
                files = [
                    self._relative(item, self.root)
                    for item in sorted(target.rglob("*"))
                    if item.is_file()
                ]
                return "\n".join(f"- {name}" for name in files) or "（目录为空）"
            return self._tree()
        if not target.exists():
            raise FileNotFoundError(f"记忆文件不存在：{path}")
        if target.stat().st_size > 200_000:
            raise ValueError("记忆文件超过 200KB，拒绝读取")
        async with aiofiles.open(target, "r", encoding="utf-8", errors="replace") as handle:
            return await handle.read()

    async def create(self, path: str, file_text: str) -> str:
        if len(file_text.encode("utf-8")) > 100_000:
            raise ValueError("单个记忆文件不能超过 100KB")
        target = self._resolve(path)
        if target == self.root:
            raise ValueError("不能把记忆根目录当作文件写入")
        async with self._lock:
            target.parent.mkdir(parents=True, exist_ok=True)
            async with aiofiles.open(target, "w", encoding="utf-8", newline="\n") as handle:
                await handle.write(file_text)
        return f"已写入 {self._relative(target, self.root)}（{len(file_text)} 字符）"

    async def str_replace(self, path: str, old_str: str, new_str: str) -> str:
        if not old_str:
            raise ValueError("old_str 不能为空")
        target = self._resolve(path)
        async with self._lock:
            text = await self.view(path)
            count = text.count(old_str)
            if count == 0:
                raise ValueError("未找到 old_str，请先用 view 查看原文")
            if count > 1:
                raise ValueError(f"old_str 出现 {count} 次，请提供更长的唯一片段")
            updated = text.replace(old_str, new_str, 1)
            async with aiofiles.open(target, "w", encoding="utf-8", newline="\n") as handle:
                await handle.write(updated)
        return f"已更新 {self._relative(target, self.root)}"

    async def insert(self, path: str, insert_line: int, file_text: str) -> str:
        target = self._resolve(path)
        async with self._lock:
            text = await self.view(path)
            lines = text.splitlines()
            index = max(0, min(int(insert_line), len(lines)))
            lines.insert(index, file_text)
            updated = "\n".join(lines)
            if text.endswith("\n"):
                updated += "\n"
            async with aiofiles.open(target, "w", encoding="utf-8", newline="\n") as handle:
                await handle.write(updated)
        return f"已在第 {insert_line} 行后插入内容：{self._relative(target, self.root)}"

    async def delete(self, path: str) -> str:
        target = self._resolve(path)
        if target == self.root:
            raise ValueError("不能删除记忆根目录")
        async with self._lock:
            if not target.exists():
                raise FileNotFoundError(f"路径不存在：{path}")
            if target.is_dir():
                try:
                    target.rmdir()
                except OSError as exc:
                    raise ValueError("目录非空，请先删除其中的文件") from exc
            else:
                target.unlink()
        return f"已删除 {path}"

    async def rename(self, old_path: str, new_path: str) -> str:
        source = self._resolve(old_path)
        destination = self._resolve(new_path)
        if not source.exists():
            raise FileNotFoundError(f"原路径不存在：{old_path}")
        if destination.exists():
            raise FileExistsError(f"目标路径已存在：{new_path}")
        async with self._lock:
            destination.parent.mkdir(parents=True, exist_ok=True)
            await asyncio.to_thread(source.rename, destination)
        return f"已重命名 {old_path} -> {new_path}"

    async def clear_all(self) -> None:  # pragma: no cover - maintenance helper
        async with self._lock:
            if self.root.exists():
                await asyncio.to_thread(shutil.rmtree, self.root)
            self.root.mkdir(parents=True, exist_ok=True)