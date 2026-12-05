from __future__ import annotations

import asyncio
import logging
from typing import Any

from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import BaseTool, create_retriever_tool
from pydantic import ConfigDict, Field

from app.config.settings import Settings
from app.repository.document_repository import DocumentRepository
from app.util.hashing import make_source_id
from app.util.text import truncate
from app.util.time import format_date, format_datetime

logger = logging.getLogger(__name__)

_DOC_LABELS = {
    "law": "法律法规",
    "case": "指导/参考案例",
    "judgment": "裁判文书",
    "other": "其他资料",
}


def _display(value: Any, fallback: str = "未注明") -> str:
    if value is None or value == "":
        return fallback
    return str(value)


def format_source_block(hit: dict[str, Any], source_id: str) -> str:
    doc_type = str(hit.get("doc_type") or "other")
    article = hit.get("article_number")
    title_line = f"《{hit['title']}》" + (f" {article}" if article else "")
    score = hit.get("score")
    score_text = f"{float(score):.3f}" if score is not None else "未知"
    return "\n".join(
        [
            f"【来源 {source_id}】{title_line}",
            (
                f"类型：{_DOC_LABELS.get(doc_type, doc_type)}"
                f" | 站点：{_display(hit.get('source_site'))}"
                f" | 法律状态：{_display(hit.get('status'))}"
            ),
            f"制定/发布机关：{_display(hit.get('authority'))}",
            (
                f"公布日期：{_display(format_date(hit.get('publish_date')))}"
                f" | 施行日期：{_display(format_date(hit.get('effective_date')))}"
                f" | 抓取时间：{_display(format_datetime(hit.get('fetched_at')))}"
            ),
            f"原文链接：{_display(hit.get('source_url'))}",
            f"相似度：{score_text}",
            "原文：",
            str(hit.get("content") or "").strip(),
        ]
    )


def build_source_metadata(hit: dict[str, Any], source_id: str) -> dict[str, Any]:
    content = str(hit.get("content") or "")
    return {
        "source_id": source_id,
        "title": str(hit.get("title") or ""),
        "doc_type": str(hit.get("doc_type") or "other"),
        "source_site": hit.get("source_site"),
        "source_url": hit.get("source_url"),
        "article_number": hit.get("article_number"),
        "authority": hit.get("authority"),
        "publish_date": format_date(hit.get("publish_date")),
        "effective_date": format_date(hit.get("effective_date")),
        "status": hit.get("status"),
        "fetched_at": format_datetime(hit.get("fetched_at")),
        "quote": truncate(content.strip(), 240, suffix="…"),
        "score": round(float(hit["score"]), 4) if hit.get("score") is not None else None,
        "document_id": str(hit.get("document_id") or ""),
        "chunk_id": str(hit.get("chunk_id") or ""),
        "chunk_index": hit.get("chunk_index"),
    }


class LegalRetriever(BaseRetriever):
    """LangChain retriever over legal_chunks (pgvector cosine similarity)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    repo: Any = Field(exclude=True)
    embeddings: Any = Field(exclude=True)
    doc_type: str
    embedding_dim: int
    top_k: int = 6
    score_threshold: float = 0.15

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun | None = None,
    ) -> list[Document]:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self._aget_relevant_documents(query, run_manager=None))
        raise RuntimeError("LegalRetriever 只支持异步调用，请使用 ainvoke/aget_relevant_documents")

    async def _aget_relevant_documents(
        self,
        query: str,
        *,
        run_manager: AsyncCallbackManagerForRetrieverRun | None = None,
    ) -> list[Document]:
        try:
            vector = await self.embeddings.aembed_query(query)
        except Exception as exc:
            model = getattr(self.embeddings, "model", "?")
            base_url = getattr(self.embeddings, "openai_api_base", None) or getattr(
                self.embeddings, "base_url", "?"
            )
            raise RuntimeError(
                f"Embedding 调用失败（model={model}, base_url={base_url}）：{exc}"
            ) from exc
        if len(vector) != self.embedding_dim:
            raise RuntimeError(
                f"Embedding 维度不一致：接口返回 {len(vector)}，配置为 {self.embedding_dim}。"
                "请检查 EMBEDDING_MODEL / EMBEDDING_DIM。"
            )

        hits = await self.repo.vector_search(
            doc_type=self.doc_type,
            embedding=vector,
            top_k=self.top_k,
            score_threshold=self.score_threshold,
        )
        if not hits:
            logger.info("知识库无命中：doc_type=%s query=%s", self.doc_type, query)
            return [
                Document(
                    page_content=(
                        "知识库中暂未检索到相关内容。请改用 browse/web_search 获取权威原文，"
                        "确认来源后通过 ingest_material 入库，再引用。"
                    ),
                    metadata={"no_result": True, "doc_type": self.doc_type},
                )
            ]

        documents: list[Document] = []
        for hit in hits:
            source_id = make_source_id(
                str(hit.get("source_url") or ""),
                str(hit.get("article_number") or ""),
                str(hit.get("content") or ""),
            )
            documents.append(
                Document(
                    page_content=format_source_block(hit, source_id),
                    metadata=build_source_metadata(hit, source_id),
                )
            )
        return documents


def build_retriever_tools(
    repo: DocumentRepository,
    embeddings: Any,
    settings: Settings,
) -> list[BaseTool]:
    definitions = [
        (
            "search_law_library",
            "law",
            (
                "检索已入库的法律法规原文（法律、行政法规、司法解释、地方性法规等）。"
                "返回带 [S-xxxxxxxx] 来源标记的原文块、法律状态、公布/施行日期、抓取时间和原文链接。"
                "涉及法条时优先使用本工具；如果结果为空或抓取时间过旧，"
                "再用 browse/fetch_url 获取官方原文并入库。"
            ),
        ),
        (
            "search_case_library",
            "case",
            (
                "检索已入库的人民法院案例库案例（指导性案例/参考案例）。"
                "返回案例要旨、案号、裁判日期、来源和 [S-xxxxxxxx] 标记。"
                "案例用于说明裁判思路，不能替代法律条文。"
            ),
        ),
        (
            "search_judgment_library",
            "judgment",
            (
                "检索已入库的中国裁判文书网判决书/裁定书。"
                "返回案号、法院、裁判日期、裁判理由和 [S-xxxxxxxx] 标记。"
                "个案具有地域、审级和时间局限，引用时必须说明这一点。"
            ),
        ),
    ]

    tools: list[BaseTool] = []
    for name, doc_type, description in definitions:
        retriever = LegalRetriever(
            repo=repo,
            embeddings=embeddings,
            doc_type=doc_type,
            embedding_dim=settings.embedding_dim,
            top_k=settings.retriever_top_k,
            score_threshold=settings.retriever_score_threshold,
        )
        tools.append(
            create_retriever_tool(
                retriever,
                name,
                description,
                response_format="content_and_artifact",
            )
        )
    return tools