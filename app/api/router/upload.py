from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from app.util.images import IMAGE_TYPES, MAX_IMAGE_BYTES, image_path

router = APIRouter(tags=["upload"])

_ALLOWED = ", ".join(sorted(IMAGE_TYPES.keys()))
_MAX_MB = MAX_IMAGE_BYTES // (1024 * 1024)


def _upload_service(request: Request):
    service = getattr(request.app.state, "upload_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="服务尚未初始化")
    return service


@router.post("/upload")
async def upload_image(
    request: Request,
    file: Annotated[UploadFile, File()],
) -> dict:
    """上传一张对话用图片，返回 image_id。

    之后把 image_id 放进 /chat/stream 请求的 images 字段即可。
    仅支持 PNG / JPEG / WebP / GIF，单张不超过 5MB；文件永久保留。
    """
    service = _upload_service(request)
    data = await file.read()
    try:
        return await service.save(
            data,
            content_type=file.content_type,
            original_name=file.filename,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/uploads/{image_id}")
async def get_image(image_id: str, request: Request) -> FileResponse:
    """按 image_id 读取已上传的图片（用于前端在历史记录里回显）。"""
    service = _upload_service(request)
    try:
        path = image_path(service.uploads_dir, image_id)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail="图片不存在") from exc
    media_type = "image/jpeg" if path.suffix.lower() == ".jpg" else None
    return FileResponse(
        path,
        media_type=media_type,
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )


@router.get("/upload/limits")
async def upload_limits() -> dict:
    """上传限制说明，供前端展示。"""
    return {
        "max_bytes": MAX_IMAGE_BYTES,
        "max_images_per_message": 5,
        "allowed_types": sorted(IMAGE_TYPES.keys()),
        "note": f"仅支持图片文件，内容与格式需一致，单张不超过 {_MAX_MB}MB，永不删除",
        "supported": _ALLOWED,
    }
