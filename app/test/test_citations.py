from __future__ import annotations

from langchain_core.documents import Document

from app.agent.core.citations import CitationStream, SourceRegistry

SOURCE_A = {
    "source_id": "S-1a2b3c4d",
    "title": "《中华人民共和国民法典》",
    "source_url": "https://flk.npc.gov.cn/detail/a",
    "doc_type": "law",
    "source_site": "国家法律法规数据库",
    "article_number": "第四百六十九条",
    "effective_date": "2021-01-01",
    "fetched_at": "2026-12-04T12:00:00+08:00",
}
SOURCE_B = {
    "source_id": "S-9f8e7d6c",
    "title": "指导案例 1 号",
    "source_url": "https://rmfyalk.court.gov.cn/detail/b",
    "doc_type": "case",
}


def test_marker_split_across_chunks() -> None:
    registry = SourceRegistry()
    registry.add_many([SOURCE_A])
    stream = CitationStream(registry)

    assert stream.feed("结论：合同成立[S-1a") == "结论：合同成立"
    assert stream.feed("2b3c4d]。") == "[1]。"
    assert stream.flush() == ""
    assert stream.used_ids == ["S-1a2b3c4d"]

    citations = registry.citations_for(stream.used_ids)
    assert citations[0]["index"] == 1
    assert citations[0]["marker"] == "[1]"
    assert citations[0]["title"] == "《中华人民共和国民法典》"


def test_multiple_and_duplicate_markers() -> None:
    registry = SourceRegistry()
    registry.add_many([SOURCE_A, SOURCE_B])
    stream = CitationStream(registry)
    text = "依据一[S-1a2b3c4d]，参考案例[S-9f8e7d6c]，再次依据[S-1a2b3c4d]。"
    output = stream.feed(text) + stream.flush()
    assert output == "依据一[1]，参考案例[2]，再次依据[1]。"
    assert stream.used_ids == ["S-1a2b3c4d", "S-9f8e7d6c"]


def test_unknown_marker_is_flagged() -> None:
    registry = SourceRegistry()
    stream = CitationStream(registry)
    output = stream.feed("无来源断言[S-ffffffff]。") + stream.flush()
    assert output == "无来源断言[来源未核]。"
    assert stream.used_ids == []


def test_fullwidth_marker_is_supported() -> None:
    registry = SourceRegistry()
    registry.add_many([SOURCE_A])
    stream = CitationStream(registry)
    output = stream.feed("依据【S-1a2b3c4d】。") + stream.flush()
    assert output == "依据[1]。"


def test_registry_collects_documents_and_dict_artifacts() -> None:
    registry = SourceRegistry()
    added_docs = registry.add_artifact(
        [Document(page_content="正文", metadata=SOURCE_A)]
    )
    added_dict = registry.add_artifact({"sources": [SOURCE_B]})
    added_list = registry.add_artifact([SOURCE_B])
    assert added_docs == 1
    assert added_dict == 1
    assert added_list == 0  # already registered
    assert registry.get("S-1a2b3c4d") is not None
    assert registry.get("S-9f8e7d6c") is not None


def test_registry_reads_documents_serialized_by_a_checkpoint() -> None:
    # A checkpoint stores a Document as a plain dict; history replay gets this
    # shape, while live streaming gets Document objects.
    registry = SourceRegistry()
    added = registry.add_artifact(
        [{"metadata": SOURCE_B, "page_content": "案例要旨", "id": None}]
    )
    assert added == 1
    assert registry.get("S-9f8e7d6c")["title"] == "指导案例 1 号"

    skipped = SourceRegistry().add_artifact(
        [{"metadata": {"no_result": True}, "page_content": "未检索到"}]
    )
    assert skipped == 0


def test_registry_ignores_no_result_document() -> None:
    registry = SourceRegistry()
    added = registry.add_artifact(
        [Document(page_content="未检索到", metadata={"no_result": True})]
    )
    assert added == 0
    assert registry.sources == {}