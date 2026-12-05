from __future__ import annotations

import logging
import time

from fastapi import APIRouter, Request

from app.util.tokens import tokenizer_name

logger = logging.getLogger(__name__)

router = APIRouter(tags=["system"])


@router.get("/health")
async def health(request: Request) -> dict:
    settings = request.app.state.settings
    db = request.app.state.db
    repo = request.app.state.document_repo
    browser_service = request.app.state.browser_service
    runtime = request.app.state.runtime
    skills = request.app.state.skills

    db_health = await db.health()
    stats = None
    warnings: list[str] = []
    if db_health.get("ok"):
        try:
            stats = await repo.stats()
        except Exception as exc:  # noqa: BLE001 - health must report, not crash
            warnings.append(f"读取知识库统计失败：{exc}")
    else:
        warnings.append(f"数据库不可用：{db_health.get('error')}")

    browser = browser_service.status()
    if not browser.get("available"):
        warnings.append(f"浏览器不可用：{browser.get('error') or '未启动'}")

    if not settings.llm_api_key:
        warnings.append("LLM_API_KEY 未配置")
    if not settings.embedding_api_key:
        warnings.append("EMBEDDING_API_KEY 未配置（部分本地服务可留空）")
    if not settings.tavily_api_key:
        warnings.append("TAVILY_API_KEY 未配置，web_search 不可用")

    if not db_health.get("ok"):
        status = "error"
    elif not browser.get("available") or not settings.llm_api_key:
        status = "degraded"
    else:
        status = "ok"

    return {
        "status": status,
        "app": settings.app_name,
        "version": settings.app_version,
        "environment": settings.app_env,
        "uptime_seconds": int(time.time() - getattr(request.app.state, "started_at", time.time())),
        "database": {
            "ok": db_health.get("ok", False),
            "error": db_health.get("error"),
            "data": stats,
        },
        "browser": browser,
        "models": {
            "llm": settings.llm_model,
            "llm_base_url": settings.llm_base_url,
            "llm_configured": bool(settings.llm_api_key),
            "embedding": settings.embedding_model,
            "embedding_dim": settings.embedding_dim,
            "embedding_base_url": settings.embedding_base_url,
            "embedding_configured": bool(settings.embedding_api_key),
            "browser_llm": settings.effective_browser_llm_model,
        },
        "usage": {
            # Embedding APIs expose no usage, so that part is always estimated.
            "embedding_tokenizer": tokenizer_name(),
        },
        "agent": {
            "tools": runtime.tool_names,
            "skills": skills.names,
            "max_iterations": settings.agent_max_iterations,
            "retriever_top_k": settings.retriever_top_k,
        },
        "warnings": warnings,
    }