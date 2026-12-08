from __future__ import annotations

from fastapi import APIRouter

from app.api.router import chat, health, upload, usage

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(chat.router)
api_router.include_router(upload.router)
api_router.include_router(usage.router)
