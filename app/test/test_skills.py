from __future__ import annotations

import pytest

from app.service.skill_service import SkillService


def _write_skill(root, name: str, description: str, body: str = "步骤一\n步骤二") -> None:
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n{body}\n",
        encoding="utf-8",
    )


@pytest.mark.asyncio
async def test_skill_index_and_load(tmp_path) -> None:
    root = tmp_path / "skills"
    _write_skill(root, "law-database", "查法规")
    _write_skill(root, "case-database", "查案例")
    service = SkillService(root)

    assert service.names == ["case-database", "law-database"]
    index = service.index_text()
    assert "law-database" in index
    assert "查法规" in index
    assert "步骤一" not in index

    body = await service.load("law-database")
    assert "步骤一" in body
    assert "步骤二" in body

    with pytest.raises(KeyError):
        await service.load("missing")


def test_duplicate_skill_names_are_ignored(tmp_path, caplog) -> None:
    root = tmp_path / "skills"
    _write_skill(root, "one", "第一个")
    second = root / "two"
    second.mkdir()
    (second / "SKILL.md").write_text(
        "---\nname: one\ndescription: 重复\n---\n正文",
        encoding="utf-8",
    )
    service = SkillService(root)
    assert service.names == ["one"]
    assert len(service._skills) == 1


def test_missing_frontmatter_is_skipped(tmp_path) -> None:
    root = tmp_path / "skills"
    directory = root / "broken"
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_text("没有 frontmatter", encoding="utf-8")
    service = SkillService(root)
    assert service.names == []