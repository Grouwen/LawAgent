from __future__ import annotations

import asyncio
from pathlib import Path

import aiofiles
from docx import Document as DocxDocument
from pypdf import PdfReader

from app.util.paths import safe_filename
from app.util.text import html_to_text, normalize_text

_TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".json", ".xml", ".csv", ".log"}
_HTML_SUFFIXES = {".html", ".htm", ".xhtml"}
_MAX_TEXT_BYTES = 20 * 1024 * 1024


async def read_bytes_async(path: Path, max_bytes: int = _MAX_TEXT_BYTES) -> bytes:
    size = path.stat().st_size
    if size > max_bytes:
        raise ValueError(f"文件过大（{size} bytes），上限为 {max_bytes} bytes")
    async with aiofiles.open(path, "rb") as handle:
        return await handle.read()


def decode_bytes(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "big5"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


async def read_text_async(path: Path, max_bytes: int = _MAX_TEXT_BYTES) -> str:
    return decode_bytes(await read_bytes_async(path, max_bytes=max_bytes))


def _extract_pdf_sync(path: Path) -> str:
    reader = PdfReader(str(path))
    if reader.is_encrypted:
        raise ValueError("PDF 已加密，无法提取文本")
    pages: list[str] = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:  # noqa: BLE001 - a damaged page should not discard the whole PDF
            pages.append("")
    text = normalize_text("\n\n".join(pages))
    if len(text) < 20:
        raise ValueError("PDF 未提取到有效文本，可能是扫描件；请下载 DOCX/HTML 版本")
    return text


def _extract_docx_sync(path: Path) -> str:
    document = DocxDocument(str(path))
    parts: list[str] = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    text = normalize_text("\n".join(parts))
    if not text:
        raise ValueError("DOCX 中未提取到文本")
    return text


async def extract_text_from_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return await asyncio.to_thread(_extract_pdf_sync, path)
    if suffix == ".docx":
        return await asyncio.to_thread(_extract_docx_sync, path)
    if suffix == ".doc":
        raise ValueError("不支持旧版 .doc，请另存为 .docx 或 .pdf 后再入库")
    if suffix in _HTML_SUFFIXES:
        _, text = html_to_text(await read_text_async(path))
        if not text:
            raise ValueError("HTML 中未提取到正文")
        return text
    if suffix in _TEXT_SUFFIXES or suffix == "":
        return normalize_text(await read_text_async(path))
    try:
        return normalize_text(await read_text_async(path))
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"无法识别文件类型 {suffix!r}：{exc}") from exc


async def write_text_async(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    async with aiofiles.open(path, "w", encoding="utf-8", newline="\n") as handle:
        await handle.write(text)


async def write_bytes_async(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    async with aiofiles.open(path, "wb") as handle:
        await handle.write(data)


def unique_path(directory: Path, filename: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    candidate = directory / safe_filename(filename)
    if not candidate.exists():
        return candidate
    stem, suffix = candidate.stem, candidate.suffix
    for index in range(1, 1000):
        alternative = directory / f"{stem}_{index}{suffix}"
        if not alternative.exists():
            return alternative
    raise RuntimeError(f"无法为 {filename} 生成唯一文件名")


_CONTENT_TYPE_SUFFIX = {
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/msword": ".doc",
    "text/html": ".html",
    "application/json": ".json",
    "text/plain": ".txt",
}


def suffix_for_content_type(content_type: str) -> str:
    content_type = (content_type or "").split(";")[0].strip().lower()
    return _CONTENT_TYPE_SUFFIX.get(content_type, "")