from __future__ import annotations

import pytest

from app.service.memory_service import MemoryService


@pytest.mark.asyncio
async def test_memory_crud(tmp_path) -> None:
    service = MemoryService(tmp_path / "memories")
    await service.ensure_core()
    assert "暂无长期记忆" in await service.read_core()

    await service.create("CORE.md", "# 用户核心记忆\n\n- 所在地：上海\n")
    assert "上海" in await service.view("CORE.md")
    assert "CORE.md" in await service.view("")

    await service.str_replace("CORE.md", "上海", "北京")
    assert "北京" in await service.view("/memories/CORE.md")

    await service.insert("CORE.md", 0, "# 标题")
    content = await service.view("CORE.md")
    assert content.startswith("# 标题\n# 用户核心记忆")

    await service.create("cases/a.md", "案件 A")
    await service.rename("cases/a.md", "cases/b.md")
    assert "案件 A" in await service.view("cases/b.md")

    await service.delete("cases/b.md")
    with pytest.raises(FileNotFoundError):
        await service.view("cases/b.md")


@pytest.mark.asyncio
async def test_memory_rejects_traversal(tmp_path) -> None:
    service = MemoryService(tmp_path / "memories")
    with pytest.raises(ValueError):
        await service.create("../escape.md", "x")
    with pytest.raises(ValueError):
        await service.view("../../escape.md")


@pytest.mark.asyncio
async def test_str_replace_requires_unique_old_string(tmp_path) -> None:
    service = MemoryService(tmp_path / "memories")
    await service.create("a.md", "重复\n重复\n")
    with pytest.raises(ValueError):
        await service.str_replace("a.md", "重复", "替换")