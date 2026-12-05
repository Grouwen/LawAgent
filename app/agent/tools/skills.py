from __future__ import annotations

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from app.service.skill_service import SkillService


class LoadSkillInput(BaseModel):
    name: str = Field(description="技能名，例如 law-database、case-database、judgment-database")
    file: str | None = Field(
        default=None,
        description="可选：读取该技能目录内的参考文件，例如 references/search-tips.md",
    )


def build_skill_tool(skills: SkillService) -> BaseTool:
    @tool(args_schema=LoadSkillInput)
    async def load_skill(name: str, file: str | None = None) -> str:
        """按需加载一个技能的完整操作步骤。

        系统提示里只列出了技能名和简介。当你要访问某个数据站点、处理来源/引用、
        或需要特定咨询流程的详细步骤时，先用本工具加载对应技能，再严格按步骤执行。
        不要凭记忆猜测网站结构或操作流程。
        """
        return await skills.load(name, file)

    return load_skill