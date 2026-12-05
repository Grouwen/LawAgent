from __future__ import annotations

import re
import unicodedata

from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.schema.document import TextChunk

_ARTICLE_HEADING = re.compile(
    r"(?m)^[ \t　]*(?P<num>第[一二三四五六七八九十百千万零〇两0-9]+条)(?=[ \t　]|$)"
)
_ARTICLE_NUM_AT_START = re.compile(r"^[ \t　]*(第[一二三四五六七八九十百千万零〇两0-9]+条)")
_ZERO_WIDTH = re.compile(r"[\u200b-\u200f\u2060\ufeff\u00ad]")
_MULTI_BLANK = re.compile(r"\n{3,}")
_MULTI_SPACE = re.compile(r"[ \t]{2,}")
_TRAILING_SPACE = re.compile(r" *\n *")


def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\xa0", " ")
    text = _ZERO_WIDTH.sub("", text)
    text = _MULTI_SPACE.sub(" ", text)
    text = _TRAILING_SPACE.sub("\n", text)
    text = _MULTI_BLANK.sub("\n\n", text)
    return text.strip()


def html_to_text(html: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "lxml")
    title = ""
    if soup.title and soup.title.string:
        title = normalize_text(soup.title.string)
    elif soup.h1:
        title = normalize_text(soup.h1.get_text(" ", strip=True))

    for tag in soup(
        ["script", "style", "noscript", "svg", "nav", "footer", "header", "form", "iframe"]
    ):
        tag.decompose()

    root = soup.find("article") or soup.find("main") or soup.body or soup
    text = root.get_text("\n", strip=True)
    return title, normalize_text(text)


def _recursive_split(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=min(chunk_overlap, max(0, chunk_size // 2)),
        separators=["\n\n", "\n", "。", "；", "！", "？", "，", " "],
        keep_separator="end",
    )
    return [chunk.strip() for chunk in splitter.split_text(text) if chunk.strip()]


def _split_law(text: str, chunk_size: int, chunk_overlap: int) -> list[TextChunk]:
    matches = list(_ARTICLE_HEADING.finditer(text))
    if not matches:
        return [
            TextChunk(index=i, content=part)
            for i, part in enumerate(_recursive_split(text, chunk_size, chunk_overlap))
        ]

    blocks: list[tuple[str | None, str]] = []
    preamble = text[: matches[0].start()].strip()
    if preamble:
        blocks.append((None, preamble))

    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        block = text[match.start() : end].strip()
        if block:
            blocks.append((match.group("num"), block))

    chunks: list[TextChunk] = []
    for article_number, block in blocks:
        if len(block) <= int(chunk_size * 1.5):
            if len(block) >= 8:
                chunks.append(TextChunk(index=len(chunks), content=block, article_number=article_number))
            continue
        for part in _recursive_split(block, chunk_size, chunk_overlap):
            if len(part) >= 8:
                chunks.append(
                    TextChunk(index=len(chunks), content=part, article_number=article_number)
                )
    return chunks


def split_document_text(
    text: str,
    doc_type: str,
    chunk_size: int = 900,
    chunk_overlap: int = 120,
    max_chunks: int = 2000,
) -> list[TextChunk]:
    """Split Chinese legal material into retrieval chunks.

    Laws are split on article headings first so a chunk normally maps to one 条.
    Cases and judgments fall back to paragraph/sentence-aware recursive splitting.
    """
    text = normalize_text(text)
    if not text:
        return []

    if doc_type == "law":
        chunks = _split_law(text, chunk_size, chunk_overlap)
    else:
        chunks = [
            TextChunk(index=i, content=part)
            for i, part in enumerate(_recursive_split(text, chunk_size, chunk_overlap))
        ]

    if len(chunks) > max_chunks:
        raise ValueError(
            f"文档切块数 {len(chunks)} 超过上限 {max_chunks}，请拆分文档或调大 MAX_CHUNKS_PER_DOCUMENT"
        )
    return chunks


def extract_title_from_text(text: str, fallback: str = "未命名文档") -> str:
    for line in normalize_text(text).splitlines():
        line = line.strip()
        if 2 <= len(line) <= 120:
            return line
    return fallback


def truncate(text: str, limit: int, suffix: str = "\n…（内容已截断）") -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + suffix