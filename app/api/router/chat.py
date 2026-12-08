from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from app.core.sse import SSE_HEADERS, event_stream
from app.schema.chat import (
    ChatRequest,
    ResumeRequest,
    ThreadListResponse,
    ThreadStateResponse,
)
from app.service.chat_service import ChatService

router = APIRouter(prefix="/chat", tags=["chat"])

_SSE_RESPONSES = {
    200: {
        "content": {"text/event-stream": {}},
        "description": (
            "SSE 事件流：thread/thinking/token/tool_start/tool_end/browser_trace/"
            "question/usage/citations/final/done"
        ),
    }
}


def _chat_service(request: Request) -> ChatService:
    service = getattr(request.app.state, "chat_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="服务尚未初始化")
    return service


@router.post("/stream", responses=_SSE_RESPONSES)
async def chat_stream(payload: ChatRequest, request: Request) -> StreamingResponse:
    service = _chat_service(request)
    events = service.stream_chat(
        message=payload.message,
        thread_id=payload.thread_id,
        user_id=payload.user_id,
        images=payload.images,
    )
    return StreamingResponse(
        event_stream(events),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


@router.post("/resume", responses=_SSE_RESPONSES)
async def chat_resume(payload: ResumeRequest, request: Request) -> StreamingResponse:
    service = _chat_service(request)
    events = service.stream_resume(
        thread_id=payload.thread_id,
        answer=payload.answer,
        interrupt_id=payload.interrupt_id,
    )
    return StreamingResponse(
        event_stream(events),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


@router.get("/threads", response_model=ThreadListResponse)
async def list_threads(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    user_id: str | None = Query(default=None, max_length=64),
) -> ThreadListResponse:
    """会话列表，按最近活动倒序（标题、末条预览、轮次、是否等待回答）。"""
    service = _chat_service(request)
    return await service.list_threads(limit=limit, offset=offset, user_id=user_id)


@router.get("/threads/{thread_id}", response_model=ThreadStateResponse)
async def get_thread(thread_id: str, request: Request) -> ThreadStateResponse:
    service = _chat_service(request)
    state = await service.get_thread_state(thread_id)
    if not state.messages and not state.pending and not state.next_nodes:
        raise HTTPException(status_code=404, detail="会话不存在")
    return state


@router.delete("/threads/{thread_id}")
async def delete_thread(thread_id: str, request: Request) -> dict:
    service = _chat_service(request)
    state = await service.get_thread_state(thread_id)
    if not state.messages and not state.pending and not state.next_nodes:
        raise HTTPException(status_code=404, detail="会话不存在")
    await service.delete_thread(thread_id)
    return {"deleted": True, "thread_id": thread_id}