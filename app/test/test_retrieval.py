from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from app.agent.core.retrieval import LegalRetriever, format_source_block


class FakeEmbeddings:
    async def aembed_query(self, query: str) -> list[float]:
        return [1.0, 0.0, 0.0]


class FakeRepo:
    def __init__(self, hits: list[dict]) -> None:
        self.hits = hits
        self.calls: list[dict] = []

    async def vector_search(self, **kwargs):
        self.calls.append(kwargs)
        return self.hits


HIT = {
    "chunk_id": "chunk-1",
    "document_id": "doc-1",
    "content": "依法成立的合同，受法律保护。",
    "article_number": "第四百六十五条",
    "chunk_index": 0,
    "title": "中华人民共和国民法典",
    "doc_type": "law",
    "source_site": "国家法律法规数据库",
    "source_url": "https://flk.npc.gov.cn/detail/1",
    "authority": "全国人民代表大会",
    "publish_date": date(2020, 5, 28),
    "effective_date": date(2021, 1, 1),
    "status": "现行有效",
    "fetched_at": datetime(2026, 12, 4, 12, 0, tzinfo=UTC),
    "score": 0.9123,
}


@pytest.mark.asyncio
async def test_retriever_formats_source_block_and_metadata() -> None:
    repo = FakeRepo([HIT])
    retriever = LegalRetriever(
        repo=repo,
        embeddings=FakeEmbeddings(),
        doc_type="law",
        embedding_dim=3,
        top_k=2,
        score_threshold=0.1,
    )
    docs = await retriever.ainvoke("合同效力")
    assert len(docs) == 1
    doc = docs[0]
    assert "【来源 S-" in doc.page_content
    assert "《中华人民共和国民法典》 第四百六十五条" in doc.page_content
    assert "现行有效" in doc.page_content
    assert "2021-01-01" in doc.page_content
    assert doc.metadata["source_id"].startswith("S-")
    assert doc.metadata["doc_type"] == "law"
    assert doc.metadata["article_number"] == "第四百六十五条"
    assert doc.metadata["score"] == 0.9123
    assert repo.calls[0]["doc_type"] == "law"


@pytest.mark.asyncio
async def test_retriever_returns_no_result_document() -> None:
    retriever = LegalRetriever(
        repo=FakeRepo([]),
        embeddings=FakeEmbeddings(),
        doc_type="case",
        embedding_dim=3,
    )
    docs = await retriever.ainvoke("不存在的案例")
    assert len(docs) == 1
    assert docs[0].metadata["no_result"] is True
    assert "暂未检索到" in docs[0].page_content


def test_source_block_contains_provenance_fields() -> None:
    block = format_source_block(HIT, "S-1a2b3c4d")
    assert "抓取时间" in block
    assert "原文链接：https://flk.npc.gov.cn/detail/1" in block
    assert "第四百六十五条" in block