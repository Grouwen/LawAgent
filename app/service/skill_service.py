from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import aiofiles
import yaml

from app.util.paths import resolve_under
from app.util.text import truncate

logger = logging.getLogger(__name__)

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
_FRONTMATTER_RE = re.compile(r"^---\s*\n(?P<meta>.*?)\n---\s*\n(?P<body>.*)$", re.DOTALL)


@dataclass(slots=True)
class Skill:
    name: str
    description: str
    path: Path
    metadata: dict = field(default_factory=dict)

    @property
    def skill_file(self) -> Path:
        return self.path / "SKILL.md"

    @property
    def files(self) -> list[str]:
        return [
            item.relative_to(self.path).as_posix()
            for item in sorted(self.path.rglob("*"))
            if item.is_file() and item.name != "SKILL.md"
        ][:50]


class SkillService:
    """Loads Agent Skills (SKILL.md with YAML frontmatter) progressively."""

    def __init__(self, skills_dir: Path, max_chars: int = 60_000) -> None:
        self.skills_dir = skills_dir
        self.max_chars = max_chars
        self._skills: dict[str, Skill] = {}
        self._load()

    def _load(self) -> None:
        if not self.skills_dir.exists():
            logger.warning("技能目录不存在：%s", self.skills_dir)
            return

        for skill_file in sorted(self.skills_dir.glob("*/SKILL.md")):
            try:
                text = skill_file.read_text(encoding="utf-8")
            except OSError as exc:
                logger.error("读取技能失败 %s：%s", skill_file, exc)
                continue

            match = _FRONTMATTER_RE.match(text)
            if not match:
                logger.error("技能缺少 YAML frontmatter：%s", skill_file)
                continue
            try:
                meta = yaml.safe_load(match.group("meta")) or {}
            except yaml.YAMLError as exc:
                logger.error("技能 frontmatter 解析失败 %s：%s", skill_file, exc)
                continue

            name = str(meta.get("name") or skill_file.parent.name).strip()
            description = str(meta.get("description") or "").strip()
            if not _NAME_RE.match(name):
                logger.error("技能名不合法（需 kebab-case）：%s", name)
                continue
            if not description:
                logger.error("技能缺少 description：%s", skill_file)
                continue
            if name in self._skills:
                logger.error("技能名重复：%s（%s）", name, skill_file)
                continue

            self._skills[name] = Skill(
                name=name,
                description=" ".join(description.split()),
                path=skill_file.parent,
                metadata=meta,
            )

        logger.info("已加载 %s 个技能：%s", len(self._skills), ", ".join(self._skills))

    @property
    def names(self) -> list[str]:
        return list(self._skills)

    def index_text(self) -> str:
        if not self._skills:
            return "（未发现技能）"
        return "\n".join(
            f"- **{skill.name}**：{skill.description}" for skill in self._skills.values()
        )

    def get(self, name: str) -> Skill:
        skill = self._skills.get(name)
        if skill is None:
            available = ", ".join(self._skills) or "无"
            raise KeyError(f"未知技能 {name!r}。可用技能：{available}")
        return skill

    async def load(self, name: str, file: str | None = None) -> str:
        skill = self.get(name)
        if file:
            target = resolve_under(skill.path, file)
            if not target.is_file():
                raise FileNotFoundError(f"技能内文件不存在：{file}")
            if target.stat().st_size > self.max_chars * 2:
                raise ValueError("技能参考文件过大")
            async with aiofiles.open(target, "r", encoding="utf-8", errors="replace") as handle:
                content = await handle.read()
            return truncate(content.strip(), self.max_chars)

        async with aiofiles.open(skill.skill_file, "r", encoding="utf-8", errors="replace") as handle:
            text = await handle.read()
        match = _FRONTMATTER_RE.match(text)
        body = match.group("body").strip() if match else text.strip()
        result = truncate(body, self.max_chars)
        if skill.files:
            result += "\n\n技能内参考文件（可按需通过 file 参数读取）：\n" + "\n".join(
                f"- {item}" for item in skill.files
            )
        return result