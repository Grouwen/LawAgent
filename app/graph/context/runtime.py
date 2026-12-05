from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import httpx
from langchain_core.tools import BaseTool

from app.agent.core.prompt import PromptBuilder
from app.config.settings import Settings
from app.repository.document_repository import DocumentRepository
from app.service.browser_service import BrowserService
from app.service.ingest_service import IngestService
from app.service.memory_service import MemoryService
from app.service.skill_service import SkillService


@dataclass
class AgentRuntime:
    settings: Settings
    llm: Any
    prompt_builder: PromptBuilder
    skills: SkillService
    memory: MemoryService
    browser: BrowserService
    ingest: IngestService
    repo: DocumentRepository
    embeddings: Any
    http_client: httpx.AsyncClient
    tavily: Any | None = None
    tools: list[BaseTool] = field(default_factory=list)

    @property
    def tool_names(self) -> list[str]:
        return [tool.name for tool in self.tools]