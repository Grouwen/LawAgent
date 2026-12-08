from __future__ import annotations

import pytest

from app.util.paths import (
    detect_source_site,
    is_public_http_url,
    resolve_under,
    safe_filename,
)


@pytest.mark.parametrize("relative", ["../secret.txt", "../../etc/passwd", "/etc/passwd", "C:/Windows/win.ini"])
def test_resolve_under_rejects_escape(tmp_path, relative: str) -> None:
    with pytest.raises(ValueError):
        resolve_under(tmp_path, relative)


def test_resolve_under_allows_nested(tmp_path) -> None:
    target = resolve_under(tmp_path, "downloads/判决书.pdf")
    assert target == (tmp_path / "downloads" / "判决书.pdf").resolve()


def test_safe_filename_strips_unsafe_characters() -> None:
    assert safe_filename('a<b>c:d"e/f?.pdf') == "f_.pdf"


def test_public_http_url_rules() -> None:
    assert is_public_http_url("https://flk.npc.gov.cn/detail?id=1")
    assert is_public_http_url("https://example.com/anything")
    assert not is_public_http_url("http://127.0.0.1:5432/")
    assert not is_public_http_url("http://localhost/")
    assert not is_public_http_url("http://192.168.1.10/a")
    assert not is_public_http_url("file:///etc/passwd")
    assert not is_public_http_url("https://user:pass@example.com/a")


def test_detect_source_site() -> None:
    assert detect_source_site("https://flk.npc.gov.cn/x") == "国家法律法规数据库"
    assert detect_source_site("https://rmfyalk.court.gov.cn/x") == "人民法院案例库"
    assert detect_source_site("https://wenshu.court.gov.cn/x") == "中国裁判文书网"
    assert detect_source_site("https://example.com/x") == "example.com"