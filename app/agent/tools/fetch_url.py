from __future__ import annotations

import json
import logging
from typing import Any, Literal

import httpx
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from app.config.settings import Settings
from app.schema.document import Source
from app.util.files import (
    decode_bytes,
    suffix_for_content_type,
    write_bytes_async,
    write_text_async,
)
from app.util.hashing import make_source_id, short_hash
from app.util.paths import (
    detect_source_site,
    hostname_of,
    is_allowed_url,
    resolve_under,
    safe_filename,
    url_file_stem,
)
from app.util.text import html_to_text, normalize_text, truncate
from app.util.time import format_datetime, utc_now

logger = logging.getLogger(__name__)

_BLOCKED_HEADERS = {
    "host",
    "authorization",
    "cookie",
    "content-length",
    "proxy-authorization",
    "proxy-connection",
}
_BINARY_SUFFIXES = {".pdf", ".docx", ".doc", ".zip", ".rar", ".7z"}
_BINARY_TYPES = (
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/msword",
    "application/octet-stream",
    "application/zip",
)


class FetchUrlInput(BaseModel):
    url: str = Field(min_length=8, max_length=2000, description="要抓取的官方页面或文件 URL")
    method: Literal["GET", "POST"] = Field(default="GET", description="HTTP 方法")
    params: dict[str, str] | None = Field(default=None, description="URL 查询参数")
    headers: dict[str, str] | None = Field(default=None, description="可选请求头；Cookie/Authorization 会被拒绝")
    json_body: dict[str, Any] | None = Field(default=None, description="POST 的 JSON 请求体")
    save_to: str | None = Field(
        default=None,
        description="可选保存文件名（相对 agent_space/downloads），例如 judgment_123.pdf",
    )


def _safe_headers(headers: dict[str, str] | None) -> dict[str, str]:
    result: dict[str, str] = {}
    for key, value in (headers or {}).items():
        key = str(key).strip()
        if not key or key.lower() in _BLOCKED_HEADERS:
            continue
        result[key] = str(value)[:2000]
    return result


def _normalize_save_to(value: str | None) -> str | None:
    if not value:
        return None
    value = value.strip().replace("\\", "/").lstrip("/")
    for prefix in ("agent_space/downloads/", "downloads/"):
        if value.startswith(prefix):
            value = value[len(prefix) :]
            break
    parts = [
        safe_filename(part)
        for part in value.split("/")
        if part not in ("", ".", "..")
    ]
    return "/".join(parts) or None


def build_fetch_url_tool(http_client: httpx.AsyncClient, settings: Settings) -> BaseTool:
    @tool(args_schema=FetchUrlInput, response_format="content_and_artifact")
    async def fetch_url(
        url: str,
        method: str = "GET",
        params: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        save_to: str | None = None,
    ) -> tuple[str, dict]:
        """用 httpx 抓取官方公开页面或文件（仅限配置的域名白名单）。

        适合：法规详情页、JSON 查询接口、PDF/DOCX 下载链接。
        页面/文件会保存到 agent_space/downloads；正文可再用 ingest_material 入库。
        需要登录、验证码或复杂 JavaScript 的页面，改用 browse。
        """
        url = url.strip()
        if not is_allowed_url(url, settings.fetch_allowed_domains):
            allowed = ", ".join(settings.fetch_allowed_domains)
            raise ValueError(f"URL 不在抓取白名单内。允许的域名：{allowed}；需要登录的页面请用 browse")

        method = method.upper()
        if method == "GET" and json_body:
            raise ValueError("GET 请求不能携带 json_body")

        request_headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/131.0 Safari/537.36 LawAgent/0.1"
            ),
            "Accept": "text/html,application/xhtml+xml,application/json,application/pdf,*/*;q=0.8",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.6",
            **_safe_headers(headers),
        }
        request_params = {str(key): str(value) for key, value in (params or {}).items()}

        try:
            async with http_client.stream(
                method,
                url,
                params=request_params or None,
                headers=request_headers,
                json=json_body,
                follow_redirects=True,
            ) as response:
                response.raise_for_status()
                final_url = str(response.url)
                if not is_allowed_url(final_url, settings.fetch_allowed_domains):
                    raise ValueError("重定向后的 URL 不在抓取白名单内")

                content_type = response.headers.get("content-type", "")
                chunks: list[bytes] = []
                total = 0
                async for chunk in response.aiter_bytes():
                    total += len(chunk)
                    if total > settings.fetch_max_bytes:
                        raise ValueError(
                            f"响应体超过上限 {settings.fetch_max_bytes} bytes，已中止"
                        )
                    chunks.append(chunk)
                data = b"".join(chunks)
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"抓取失败：HTTP {exc.response.status_code} {exc.response.reason_phrase}"
            ) from exc
        except httpx.HTTPError as exc:
            raise RuntimeError(f"抓取失败：{exc}") from exc

        if not data:
            raise ValueError("响应内容为空")

        suffix = suffix_for_content_type(content_type)
        url_path = final_url.split("?", 1)[0]
        if not suffix:
            for candidate in _BINARY_SUFFIXES:
                if url_path.lower().endswith(candidate):
                    suffix = candidate
                    break
        is_binary = suffix in _BINARY_SUFFIXES or any(
            item in content_type.lower() for item in _BINARY_TYPES
        )

        now = format_datetime(utc_now())
        title = ""
        text_preview = ""
        saved_path = None

        if is_binary:
            suffix = suffix or ".bin"
            filename = _normalize_save_to(save_to) or (
                f"{url_file_stem(final_url)}_{short_hash(final_url)}{suffix}"
            )
            if not filename.lower().endswith(suffix):
                filename += suffix
            target = resolve_under(settings.downloads_dir, filename)
            target.parent.mkdir(parents=True, exist_ok=True)
            await write_bytes_async(target, data)
            saved_path = target
            title = safe_filename(target.stem)
        else:
            raw_text = decode_bytes(data)
            if "html" in content_type.lower() or url_path.lower().endswith((".html", ".htm")):
                page_title, page_text = html_to_text(raw_text)
                title = page_title or url_file_stem(final_url)
                text_preview = page_text
                save_text = page_text
                extension = ".txt"
            elif "json" in content_type.lower() or url_path.lower().endswith(".json"):
                try:
                    parsed = json.loads(raw_text)
                    save_text = json.dumps(parsed, ensure_ascii=False, indent=2)
                except json.JSONDecodeError:
                    save_text = raw_text
                title = url_file_stem(final_url)
                text_preview = save_text
                extension = ".json"
            else:
                save_text = normalize_text(raw_text)
                title = url_file_stem(final_url)
                text_preview = save_text
                extension = ".txt"

            if not text_preview.strip():
                raise ValueError("页面未提取到有效文本，可能需要用 browse 渲染")

            filename = _normalize_save_to(save_to) or (
                f"{url_file_stem(final_url)}_{short_hash(final_url)}{extension}"
            )
            if "." not in filename.rsplit("/", 1)[-1]:
                filename += extension
            target = resolve_under(settings.downloads_dir, filename)
            target.parent.mkdir(parents=True, exist_ok=True)
            await write_text_async(target, save_text)
            saved_path = target

        relative_path = saved_path.relative_to(settings.agent_space_dir).as_posix()
        source_id = make_source_id(final_url, "fetch", title)
        doc_type = "other"
        host = hostname_of(final_url)
        if host.endswith("flk.npc.gov.cn"):
            doc_type = "law"
        elif host.endswith("rmfyalk.court.gov.cn"):
            doc_type = "case"
        elif host.endswith("wenshu.court.gov.cn"):
            doc_type = "judgment"

        source = Source(
            source_id=source_id,
            title=title or host,
            source_url=final_url,
            doc_type=doc_type,
            source_site=detect_source_site(final_url),
            fetched_at=now,
            quote=truncate(text_preview.strip(), 240, suffix="…") if text_preview else None,
        )

        preview = truncate(text_preview.strip(), settings.browse_output_max_chars)
        lines = [
            f"抓取成功：{final_url}",
            f"类型：{content_type or '未知'} | 大小：{len(data)} bytes",
            f"标题：{title or '未识别'}",
            f"保存路径：{relative_path}",
            f"来源标记：[{source_id}]",
        ]
        if is_binary:
            lines.append("该文件为二进制格式，已保存；请调用 ingest_material(file_path=上述路径, ...) 入库。")
        else:
            lines.extend(["", "内容预览：", preview])
        return "\n".join(lines), {"sources": [source.to_dict()]}

    return fetch_url