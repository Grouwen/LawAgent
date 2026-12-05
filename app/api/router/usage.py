from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Query, Request

from app.repository.usage_repository import UsageRepository
from app.schema.chat import THREAD_ID_PATTERN

router = APIRouter(prefix="/usage", tags=["usage"])


def _usage_repo(request: Request) -> UsageRepository:
    repo = getattr(request.app.state, "usage_repo", None)
    if repo is None:
        raise HTTPException(status_code=503, detail="服务尚未初始化")
    return repo


@router.get("/summary")
async def usage_summary(
    request: Request,
    days: int | None = Query(default=None, ge=1, le=3650),
) -> dict:
    """Token 用量累计，跨会话（全局）；`days` 为空表示全部历史。"""
    return await _usage_repo(request).get_summary(days=days)


@router.get("/threads/{thread_id}")
async def thread_usage(
    request: Request,
    thread_id: Annotated[str, Path(pattern=THREAD_ID_PATTERN)],
    limit: int = Query(default=50, ge=1, le=500),
) -> dict:
    """单个会话的用量汇总与逐轮明细（最近 `limit` 轮）。"""
    usage = await _usage_repo(request).get_thread_usage(thread_id, limit=limit)
    if not usage["events"]:
        raise HTTPException(status_code=404, detail="该会话暂无 token 用量记录")
    return usage
