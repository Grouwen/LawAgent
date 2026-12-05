from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined, TemplateNotFound
from langchain_core.messages import SystemMessage

from app.config.settings import Settings
from app.service.memory_service import MemoryService
from app.service.skill_service import SkillService
from app.util.time import current_date_text, current_datetime_text


class PromptBuilder:
    def __init__(
        self,
        settings: Settings,
        skills: SkillService,
        memory: MemoryService,
    ) -> None:
        self.settings = settings
        self.skills = skills
        self.memory = memory
        self._env = Environment(
            loader=FileSystemLoader(str(settings.prompts_dir)),
            autoescape=False,
            trim_blocks=True,
            lstrip_blocks=True,
            undefined=StrictUndefined,
        )
        # Fail at startup, not on the first chat turn. The text is static, so
        # keep it in memory: the system prefix stays byte-identical across calls.
        self._agent_doc = self._load_agent_doc()

    def _load_agent_doc(self) -> str:
        path = self.settings.agent_doc_path
        if not path.is_file():
            raise RuntimeError(f"运行环境说明不存在：{path}")
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            raise RuntimeError(f"运行环境说明为空：{path}")
        return text

    def read_agent_doc(self) -> str:
        return self._agent_doc

    def _render(self, template_name: str, **context: object) -> str:
        try:
            template = self._env.get_template(template_name)
        except TemplateNotFound as exc:
            raise RuntimeError(
                f"提示词模板不存在：{self.settings.prompts_dir / template_name}"
            ) from exc
        return template.render(**context).strip()

    async def build_system_message(self) -> SystemMessage:
        """The leading system message of every model call.

        Two text blocks in order: the runtime description (static, so it forms
        the stable front of the prompt), then the rendered rules, which carry
        the current time and memory. langchain_anthropic accepts only one
        leading system message, so both blocks share it.
        """
        return SystemMessage(
            content=[
                {"type": "text", "text": self.read_agent_doc()},
                {"type": "text", "text": await self.build_system_prompt()},
            ]
        )

    async def build_system_prompt(self) -> str:
        core_memory = await self.memory.read_core()
        if "暂无长期记忆" in core_memory:
            core_memory = "（暂无长期记忆）"
        return self._render(
            "system.jinja2",
            current_date=current_date_text(),
            current_datetime=current_datetime_text(),
            skills_index=self.skills.index_text(),
            core_memory=core_memory,
            freshness_days=self.settings.data_freshness_days,
            max_iterations=self.settings.agent_max_iterations,
            retriever_top_k=self.settings.retriever_top_k,
            agent_space_dir=str(self.settings.agent_space_dir),
            downloads_dir=str(self.settings.downloads_dir),
        )

    def build_browse_task(
        self,
        task: str,
        start_url: str | None = None,
        site: str | None = None,
    ) -> str:
        return self._render(
            "browse_task.jinja2",
            task=task.strip(),
            start_url=(start_url or "").strip() or None,
            site=(site or "").strip() or None,
            downloads_dir=str(self.settings.downloads_dir),
        )

    @property
    def prompts_dir(self) -> Path:
        return self.settings.prompts_dir
