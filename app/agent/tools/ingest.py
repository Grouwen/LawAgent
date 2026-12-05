from __future__ import annotations

from typing import Literal

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from app.service.ingest_service import IngestService
from app.util.time import current_datetime_text


class IngestInput(BaseModel):
    title: str = Field(min_length=2, max_length=300, description="文档标题，例如《中华人民共和国民法典》")
    source_url: str = Field(
        min_length=8,
        max_length=2000,
        description="官方原文链接；必须是可访问的 http(s) 地址，用于溯源",
    )
    doc_type: Literal["law", "case", "judgment", "other"] = Field(
        default="law",
        description="law=法律法规/司法解释；case=人民法院案例库案例；judgment=裁判文书；other=其他",
    )
    file_path: str | None = Field(
        default=None,
        description="agent_space 下的文件相对路径，例如 downloads/xxx.pdf；与 text 二选一",
    )
    text: str | None = Field(
        default=None,
        description="直接提供的正文；与 file_path 二选一。适合 browse 已提取的页面文本",
    )
    authority: str | None = Field(default=None, description="制定机关/发布法院等")
    publish_date: str | None = Field(default=None, description="公布日期，YYYY-MM-DD")
    effective_date: str | None = Field(default=None, description="施行日期，YYYY-MM-DD")
    status: str | None = Field(default=None, description="法律状态：现行有效/已修改/已废止/尚未生效")
    source_site: str | None = Field(default=None, description="来源站点名称，留空则自动识别")
    doc_number: str | None = Field(default=None, description="发文字号/案号等")


def build_ingest_tool(ingest_service: IngestService) -> BaseTool:
    @tool(args_schema=IngestInput, response_format="content_and_artifact")
    async def ingest_material(
        title: str,
        source_url: str,
        doc_type: Literal["law", "case", "judgment", "other"] = "law",
        file_path: str | None = None,
        text: str | None = None,
        authority: str | None = None,
        publish_date: str | None = None,
        effective_date: str | None = None,
        status: str | None = None,
        source_site: str | None = None,
        doc_number: str | None = None,
    ) -> tuple[str, dict]:
        """把已获取的官方原文切块、向量化并写入 pgvector 知识库。

        入库后即可用 search_law_library / search_case_library /
        search_judgment_library 检索，并获得稳定的 [S-xxxxxxxx] 引用来源。
        必须提供官方 source_url；标题、公布/施行日期、法律状态、制定机关等元数据
        越完整，后续溯源越可靠。重复入库同一 URL 会自动更新；内容未变化则只刷新抓取时间。
        """
        has_file = bool(file_path and file_path.strip())
        has_text = bool(text and text.strip())
        if has_file and has_text:
            raise ValueError("file_path 与 text 只能二选一")
        if not has_file and not has_text:
            raise ValueError("必须提供 file_path 或 text 之一")

        if has_file:
            outcome = await ingest_service.ingest_file(
                file_path=file_path,
                title=title,
                source_url=source_url,
                doc_type=doc_type,
                authority=authority,
                publish_date=publish_date,
                effective_date=effective_date,
                status=status,
                source_site=source_site,
                extra_metadata={"doc_number": doc_number} if doc_number else None,
            )
        else:
            outcome = await ingest_service.ingest_text(
                title=title,
                source_url=source_url,
                text=text or "",
                doc_type=doc_type,
                authority=authority,
                publish_date=publish_date,
                effective_date=effective_date,
                status=status,
                source_site=source_site,
                extra_metadata={"doc_number": doc_number} if doc_number else None,
            )

        source = outcome.source
        lines = [
            f"入库完成：{outcome.title}",
            f"状态：{outcome.summary()}",
            f"document_id：{outcome.document_id}",
            f"切块数：{outcome.chunk_count}",
            f"处理时间：{current_datetime_text()}",
        ]
        if source:
            lines.extend(
                [
                    f"来源标记：[{source.source_id}]",
                    f"原文链接：{source.source_url}",
                    f"来源站点：{source.source_site or '未注明'}",
                    f"抓取时间：{source.fetched_at or '未注明'}",
                ]
            )
        if outcome.embedding_tokens:
            lines.append(
                f"Embedding 估算：{outcome.embedding_tokens} tokens"
                f"（{outcome.embedding_requests} 次请求，estimated）"
            )
        lines.append("现在可以用对应的 search_*_library 工具检索并引用原文段落。")
        artifact = {"sources": [source.to_dict()]} if source else {"sources": []}
        if outcome.embedding_tokens or outcome.embedding_requests:
            artifact["usage"] = {
                "component": "embedding",
                "input_tokens": outcome.embedding_tokens,
                "output_tokens": 0,
                "cache_read_tokens": 0,
                "cache_creation_tokens": 0,
                "total_tokens": outcome.embedding_tokens,
                "requests": outcome.embedding_requests,
                "cost_usd": None,
                "model": ingest_service.settings.embedding_model,
                "estimated": True,
                "duration_ms": None,
            }
        return "\n".join(lines), artifact

    return ingest_material