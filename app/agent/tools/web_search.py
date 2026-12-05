from __future__ import annotations

import logging
from typing import Any

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from app.config.settings import Settings
from app.schema.document import Source
from app.util.hashing import make_source_id
from app.util.paths import hostname_of
from app.util.text import truncate
from app.util.time import format_datetime, utc_now

logger = logging.getLogger(__name__)


class WebSearchInput(BaseModel):
    query: str = Field(min_length=2, max_length=500, description="检索关键词或自然语言问题")
    max_results: int = Field(default=5, ge=1, le=10, description="返回结果数量")
    include_domains: list[str] | None = Field(
        default=None,
        description="可选：限定域名，例如 ['gov.cn', 'court.gov.cn']",
    )
    time_range: str | None = Field(
        default=None,
        description="可选时间范围：day / week / month / year",
    )


def build_web_search_tool(tavily_client: Any | None, settings: Settings) -> BaseTool:
    @tool(args_schema=WebSearchInput, response_format="content_and_artifact")
    async def web_search(
        query: str,
        max_results: int = 5,
        include_domains: list[str] | None = None,
        time_range: str | None = None,
    ) -> tuple[str, dict]:
        """联网搜索公开网页，用于发现最新法律法规、司法解释、官方解读或新闻。

        搜索结果只是线索：涉及法律依据时，应优先打开官方原文，通过
        ingest_material 入库后再引用。不要把搜索摘要当作法条原文。
        """
        if tavily_client is None:
            raise ValueError("TAVILY_API_KEY 未配置，web_search 不可用")

        limit = min(max(1, max_results), 10)
        kwargs: dict[str, Any] = {
            "query": query,
            "max_results": limit,
            "search_depth": "advanced",
            "include_answer": False,
        }
        if include_domains:
            kwargs["include_domains"] = include_domains
        if time_range in {"day", "week", "month", "year"}:
            kwargs["time_range"] = time_range

        response = await tavily_client.search(**kwargs)
        results = response.get("results") or []
        if not results:
            return "未搜索到相关结果。", {"sources": []}

        now = format_datetime(utc_now())
        sources: list[Source] = []
        lines = [f"联网搜索：{query}", ""]
        for index, item in enumerate(results, start=1):
            url = str(item.get("url") or "").strip()
            title = str(item.get("title") or "").strip() or hostname_of(url) or f"结果 {index}"
            content = truncate(str(item.get("content") or "").strip(), 800, suffix="…")
            score = item.get("score")
            source_id = make_source_id(url, "web", title)
            source = Source(
                source_id=source_id,
                title=title,
                source_url=url,
                doc_type="web",
                source_site=hostname_of(url),
                publish_date=str(item.get("published_date") or "") or None,
                fetched_at=now,
                quote=truncate(content, 200, suffix="…") if content else None,
                score=float(score) if isinstance(score, int | float) else None,
            )
            sources.append(source)
            lines.extend(
                [
                    f"{index}. [{source_id}] {title}",
                    f"   URL: {url}",
                    f"   发布：{item.get('published_date') or '未注明'}",
                    f"   摘要：{content or '（无摘要）'}",
                    "",
                ]
            )
        lines.append("提示：引用前请核实原文；官方原文可用 fetch_url 或 browse 打开并入库。")
        return "\n".join(lines), {"sources": [source.to_dict() for source in sources]}

    return web_search