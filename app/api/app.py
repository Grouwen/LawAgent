from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from tavily import AsyncTavilyClient

from app.agent.agents.graph import build_legal_agent_graph
from app.agent.core.embeddings import build_embeddings
from app.agent.core.llm import build_chat_model, redact_key
from app.agent.core.prompt import PromptBuilder
from app.agent.tools.registry import build_tools
from app.api.router.router import api_router
from app.config.logging import setup_logging
from app.config.settings import get_settings
from app.graph.context.runtime import AgentRuntime
from app.repository.database import Database
from app.repository.document_repository import DocumentRepository
from app.repository.thread_repository import ThreadRepository
from app.repository.usage_repository import UsageRepository
from app.service.browser_service import BrowserService
from app.service.chat_service import ChatService
from app.service.ingest_service import IngestService
from app.service.memory_service import MemoryService
from app.service.skill_service import SkillService
from app.service.upload_service import UploadService
from app.util.tokens import preload_encoding

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    settings = get_settings()
    settings.ensure_directories()
    setup_logging(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        stack = AsyncExitStack()
        db = Database(settings)
        http_client: httpx.AsyncClient | None = None
        browser_service: BrowserService | None = None
        embeddings = None
        try:
            await db.connect()
            await preload_encoding()
            checkpointer = await stack.enter_async_context(
                AsyncPostgresSaver.from_conn_string(settings.database_url)
            )
            await checkpointer.setup()

            embeddings = build_embeddings(settings)
            repo = DocumentRepository(db.pool)
            skills = SkillService(settings.skills_dir)
            memory = MemoryService(settings.memory_dir)
            await memory.ensure_core()
            prompt_builder = PromptBuilder(settings, skills, memory)

            http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(settings.fetch_timeout_seconds),
                follow_redirects=True,
            )
            tavily_client = (
                AsyncTavilyClient(
                    api_key=settings.tavily_api_key,
                    client=http_client,
                )
                if settings.tavily_api_key
                else None
            )

            ingest_service = IngestService(settings, repo, embeddings)
            browser_service = BrowserService(settings, prompt_builder)
            llm = build_chat_model(settings)
            upload_service = UploadService(settings.uploads_dir)

            runtime = AgentRuntime(
                settings=settings,
                llm=llm,
                prompt_builder=prompt_builder,
                skills=skills,
                memory=memory,
                browser=browser_service,
                ingest=ingest_service,
                repo=repo,
                embeddings=embeddings,
                http_client=http_client,
                tavily=tavily_client,
            )
            runtime.tools = build_tools(runtime)
            graph = build_legal_agent_graph(runtime, checkpointer=checkpointer)
            usage_repo = UsageRepository(db.pool)
            thread_repo = ThreadRepository(db.pool)
            chat_service = ChatService(
                graph, settings, checkpointer, usage_repo, thread_repo
            )

            app.state.settings = settings
            app.state.db = db
            app.state.checkpointer = checkpointer
            app.state.document_repo = repo
            app.state.usage_repo = usage_repo
            app.state.thread_repo = thread_repo
            app.state.skills = skills
            app.state.memory = memory
            app.state.upload_service = upload_service
            app.state.browser_service = browser_service
            app.state.runtime = runtime
            app.state.graph = graph
            app.state.chat_service = chat_service
            app.state.started_at = time.time()

            logger.info(
                "LawAgent 启动：llm=%s base=%s key=%s | embedding=%s dim=%s base=%s | db=%s",
                settings.llm_model,
                settings.llm_base_url,
                redact_key(settings.llm_api_key),
                settings.embedding_model,
                settings.embedding_dim,
                settings.embedding_base_url,
                _safe_db_label(settings.database_url),
            )
            logger.info("可用工具：%s", ", ".join(runtime.tool_names))

            await browser_service.start()
            yield
        finally:
            if browser_service is not None:
                await browser_service.close()
            if http_client is not None:
                await http_client.aclose()
            if embeddings is not None:
                client = getattr(embeddings, "async_client", None)
                if client is not None:
                    try:
                        await client.close()
                    except Exception:
                        logger.debug("关闭 embedding 客户端失败", exc_info=True)
            await stack.aclose()
            await db.close()
            logger.info("LawAgent 已关闭")

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "对话式法律咨询 Agent：先问清事实，再给结论、依据与行动建议，"
            "所有法律材料带来源、抓取时间与引用标记。"
        ),
        lifespan=lifespan,
    )

    origins = settings.cors_origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials="*" not in origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(api_router, prefix=settings.api_prefix)

    @app.get("/", tags=["system"])
    async def root() -> dict:
        return {
            "name": settings.app_name,
            "version": settings.app_version,
            "api_prefix": settings.api_prefix,
            "docs": "/docs",
            "health": f"{settings.api_prefix}/health",
            "chat_stream": f"{settings.api_prefix}/chat/stream",
            "chat_resume": f"{settings.api_prefix}/chat/resume",
            "chat_threads": f"{settings.api_prefix}/chat/threads",
            "upload_image": f"{settings.api_prefix}/upload",
            "usage_summary": f"{settings.api_prefix}/usage/summary",
        }

    return app


def _safe_db_label(database_url: str) -> str:
    try:
        from urllib.parse import urlparse

        parsed = urlparse(database_url)
        return f"{parsed.hostname}:{parsed.port or 5432}/{parsed.path.lstrip('/')}"
    except Exception:  # noqa: BLE001 - diagnostic label must never break startup
        return "（无法解析）"