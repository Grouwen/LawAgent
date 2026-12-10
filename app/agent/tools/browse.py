from __future__ import annotations

import asyncio
import contextlib
import logging
import re
from typing import Any

from langchain_core.callbacks import adispatch_custom_event
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from app.config.settings import Settings
from app.schema.document import Source
from app.service.browse_trace import TRACE_EVENT
from app.service.browser_service import BrowserService
from app.util.files import write_text_async
from app.util.hashing import make_source_id, short_hash
from app.util.paths import hostname_of, is_public_host
from app.util.text import truncate
from app.util.time import format_datetime, utc_now

logger = logging.getLogger(__name__)

_URL_RE = re.compile(r"https?://[^\s<>\"'）)】\]]+")
_LOGIN_RE = re.compile(r"LOGIN_REQUIRED\s*[:：]?\s*([^\n]*)", re.IGNORECASE)
_AUTH_URL_HINTS = ("login", "passport", "captcha", "signin", "auth")


async def _forward_trace(events: asyncio.Queue[dict[str, Any] | None]) -> None:
    """Relay the browser worker's trace events into the running graph as they arrive.

    They leave through astream_events as `on_custom_event`, between the tool's
    own start and end and carrying its run_id, so the client sees each sub-agent
    step while the browse call is still running.
    """
    seq = 0
    while True:
        item = await events.get()
        if item is None:
            return
        seq += 1
        await adispatch_custom_event(TRACE_EVENT, {"seq": seq, **item})


class BrowseInput(BaseModel):
    task: str = Field(
        min_length=3,
        max_length=4000,
        description="交给浏览器子代理的具体任务，例如搜索关键词、打开详情页、提取哪些字段、是否下载",
    )
    start_url: str | None = Field(
        default=None,
        max_length=2000,
        description="起始 URL；必须来自技能中给出的官方站点地址",
    )
    site: str | None = Field(
        default=None,
        max_length=100,
        description="站点名称，例如 国家法律法规数据库 / 人民法院案例库 / 中国裁判文书网",
    )


def _infer_doc_type(url: str) -> str:
    host = hostname_of(url)
    if host.endswith("flk.npc.gov.cn"):
        return "law"
    if host.endswith("rmfyalk.court.gov.cn"):
        return "case"
    if host.endswith("wenshu.court.gov.cn"):
        return "judgment"
    return "other"


def _clean_url(url: str) -> str:
    return url.rstrip(".,;:!?，。；：！？、")


def _extract_urls(text: str, start_url: str | None) -> list[str]:
    urls: list[str] = []
    if start_url:
        urls.append(start_url)
    for match in _URL_RE.finditer(text):
        candidate = _clean_url(match.group(0))
        if any(hint in candidate.lower() for hint in _AUTH_URL_HINTS):
            continue
        if candidate not in urls:
            urls.append(candidate)
        if len(urls) >= 8:
            break
    return urls


def _extract_title(text: str) -> str | None:
    for line in text.splitlines():
        line = line.strip().lstrip("#").strip()
        for prefix in ("标题：", "标题:", "Title:", "Title：", "页面标题："):
            if line.startswith(prefix):
                value = line[len(prefix) :].strip()
                if value:
                    return truncate(value, 160)
    return None


def _build_sources(text: str, start_url: str | None) -> list[Source]:
    page_title = _extract_title(text)
    now = format_datetime(utc_now())
    sources: list[Source] = []
    for index, url in enumerate(_extract_urls(text, start_url)):
        host = hostname_of(url)
        source = Source(
            source_id=make_source_id(url, "browse"),
            title=page_title if index == 0 and page_title else host or "浏览页面",
            source_url=url,
            doc_type=_infer_doc_type(url),
            source_site=host,
            fetched_at=now,
            quote=truncate(text.strip(), 240, suffix="…") if index == 0 else None,
        )
        sources.append(source)
    return sources


def build_browse_tool(browser: BrowserService, settings: Settings) -> BaseTool:
    @tool(args_schema=BrowseInput, response_format="content_and_artifact")
    async def browse(
        task: str,
        start_url: str | None = None,
        site: str | None = None,
    ) -> tuple[str, dict]:
        """用可见浏览器完成一次网页检索/浏览/下载任务。

        是 fetch_url 失败后的兜底：页面需要 JavaScript 渲染、站点交互
        或 fetch 拿不到有效正文时使用。
        调用前先 load_skill 加载对应站点技能，按技能给出的 URL 和字段要求写 task。
        浏览器会保持登录状态；如果返回 LOGIN_REQUIRED，必须先 ask_user 让用户在
        弹出的浏览器窗口中手动登录，然后重试。
        需要下载时，浏览器会把文件保存到 agent_space/downloads，返回相对路径，
        之后用 ingest_material 入库。
        """
        if start_url:
            host = hostname_of(start_url)
            if not host or not is_public_host(host):
                raise ValueError("start_url 必须是公网 http(s) 地址，不能是本机或内网地址")

        events: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def emit(item: dict[str, Any]) -> None:
            # Runs on the browser worker thread: hand the item to this loop.
            with contextlib.suppress(RuntimeError):  # the loop is already closed
                loop.call_soon_threadsafe(events.put_nowait, item)

        forward = asyncio.create_task(_forward_trace(events))
        try:
            result = await browser.run_task(
                task=task, start_url=start_url, site=site, on_event=emit
            )
        except BaseException:
            forward.cancel()
            raise
        # The sentinel closes the forwarder once everything the worker sent is out.
        events.put_nowait(None)
        await forward

        # The sub-agent's own spend, also when it stopped for a login.
        usage_artifact: dict = {}
        if result.usage:
            usage_artifact["usage"] = {
                **dict(result.usage),
                "component": "browser_llm",
                "cost_usd": result.cost_usd,
                "duration_ms": result.duration_ms,
            }

        login_required = bool(_LOGIN_RE.search(result.text[:2000] if result.text else ""))
        if not login_required and result.text:
            login_required = any(
                hint in result.text[:4000]
                for hint in ("请先登录", "登录后查看", "扫码登录", "用户登录", "立即登录", "登录/注册")
            )
        if login_required:
            target = site or hostname_of(start_url or "") or "目标站点"
            content = (
                f"LOGIN_REQUIRED：{target}\n"
                "目标站点要求登录，浏览器子代理已停止，没有编造页面内容。\n"
                "请立即调用 ask_user 提示用户在可见浏览器窗口中完成登录"
                "（不要把账号密码发给工具，也不要在网页里代替用户输入）。\n"
                "给用户的选项建议：['已登录，请重试', '跳过该站点，改用公开来源']。\n"
                "用户确认已登录后再调用 browse 重试同一任务；若用户选择跳过，"
                "改用 search_*_library / web_search，并明确告知检索范围受限。"
            )
            return content, {"sources": [], **usage_artifact}

        text = result.text or ""
        if not text.strip():
            text = "（浏览器任务未返回有效正文）"

        if len(text) > settings.browse_output_max_chars:
            filename = f"browse_{utc_now():%Y%m%d_%H%M%S}_{short_hash(text)}.txt"
            saved = settings.downloads_dir / filename
            await write_text_async(saved, text)
            relative = saved.relative_to(settings.agent_space_dir).as_posix()
            text = (
                truncate(text, settings.browse_output_max_chars)
                + f"\n\n完整浏览结果已保存：{relative}\n"
                "如需引用全文，请调用 ingest_material(file_path=该路径, ...) 入库。"
            )

        sources = (
            _build_sources(result.text or "", start_url)
            if result.status == "completed"
            else []
        )
        lines = [f"浏览状态：{result.status}"]
        if result.error:
            lines.append(f"错误：{result.error}")
        lines.extend(["", "浏览结果：", text.strip()])

        if result.status != "completed":
            progress = (result.trace or {}).get("progress") or []
            progress_lines = [f"- {line}" for line in progress] or [
                "- （子代理在任何步骤产出前就失败，没有可总结的进展）"
            ]
            failure_note = (
                "失败处理：不要把以上内容当作任务结果。可原样重试一次；仍失败时"
                "改用 fetch_url / web_search 或 ask_user 说明该站点暂时无法浏览，"
                "不得编造页面内容。"
            )
            lines.extend(
                [
                    "",
                    "子代理执行进展（失败前的逐步小结，不是最终结果）：",
                    *progress_lines,
                    "",
                    failure_note,
                ]
            )

        if result.downloads:
            lines.extend(
                [
                    "",
                    "下载文件（相对 agent_space 的路径，可直接传给 ingest_material）：",
                    *[f"- {path}" for path in result.downloads],
                ]
            )

        if sources:
            lines.extend(["", "本次浏览来源（正文引用时使用对应标记）："])
            lines.extend(
                f"[{source.source_id}] {source.title} - {source.source_url}" for source in sources
            )

        content = "\n".join(lines)
        artifact: dict = {
            "sources": [source.to_dict() for source in sources],
            "success": result.status == "completed",
            **usage_artifact,
        }
        if result.trace:
            # How the run went and where its full step-by-step record was saved.
            artifact["trace"] = result.trace
        return content, artifact

    return browse