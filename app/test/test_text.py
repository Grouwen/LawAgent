from __future__ import annotations

from app.util.text import (
    extract_title_from_text,
    html_to_text,
    normalize_text,
    split_document_text,
)


def test_normalize_text_removes_zero_width_and_extra_blank_lines() -> None:
    raw = "A\u200bB\r\n\r\n\r\n  C  \n"
    assert normalize_text(raw) == "AB\n\nC"


def test_split_law_by_article() -> None:
    text = (
        "中华人民共和国民法典\n\n"
        "第一条 为了保护民事主体的合法权益，调整民事关系，维护社会和经济秩序，制定本法。\n\n"
        "第二条 民法调整平等主体的自然人、法人和非法人组织之间的人身关系和财产关系。\n\n"
        "第三条 民事主体的人身权利、财产权利以及其他合法权益受法律保护，任何组织或者个人不得侵犯。"
    )
    chunks = split_document_text(text, "law", chunk_size=100, chunk_overlap=10)
    articles = [chunk.article_number for chunk in chunks if chunk.article_number]
    assert "第一条" in articles
    assert "第二条" in articles
    assert "第三条" in articles
    first = next(chunk for chunk in chunks if chunk.article_number == "第一条")
    assert first.content.startswith("第一条")
    assert "调整民事关系" in first.content


def test_long_article_is_split_but_keeps_article_number() -> None:
    sentences = "。".join(
        f"第{i}项内容涉及民事权利义务的认定和救济方式，需要结合具体事实判断"
        for i in range(1, 12)
    )
    text = f"第一条 {sentences}。"
    chunks = split_document_text(text, "law", chunk_size=60, chunk_overlap=10)
    assert len(chunks) > 1
    assert all(chunk.article_number == "第一条" for chunk in chunks)
    assert all(len(chunk.content) <= 120 for chunk in chunks)


def test_case_text_uses_recursive_split() -> None:
    text = "\n\n".join(f"第{i}段。" + "事实与理由。" * 20 for i in range(1, 6))
    chunks = split_document_text(text, "case", chunk_size=120, chunk_overlap=20)
    assert len(chunks) > 2
    assert all(chunk.article_number is None for chunk in chunks)


def test_html_to_text_removes_scripts_and_keeps_body() -> None:
    html = """
    <html><head><title>测试判决书</title><script>alert(1)</script></head>
    <body><nav>导航</nav><article><h1>民事判决书</h1><p>本院认为，合同有效。</p></article>
    <footer>页脚</footer></body></html>
    """
    title, text = html_to_text(html)
    assert title == "测试判决书"
    assert "本院认为" in text
    assert "alert" not in text
    assert "页脚" not in text


def test_extract_title_from_text() -> None:
    assert extract_title_from_text("\n\n《中华人民共和国民法典》\n正文") == "《中华人民共和国民法典》"