from __future__ import annotations

import pytest

from app.util.paths import (
    detect_source_site,
    is_allowed_url,
    resolve_under,
    safe_filename,
)

ALLOWED = ["flk.npc.gov.cn", "rmfyalk.court.gov.cn", "wenshu.court.gov.cn"]


@pytest.mark.parametrize("relative", ["../secret.txt", "../../etc/passwd", "/etc/passwd", "C:/Windows/win.ini"])
def test_resolve_under_rejects_escape(tmp_path, relative: str) -> None:
    with pytest.raises(ValueError):
        resolve_under(tmp_path, relative)


def test_resolve_under_allows_nested(tmp_path) -> None:
    target = resolve_under(tmp_path, "downloads/判决书.pdf")
    assert target == (tmp_path / "downloads" / "判决书.pdf").resolve()


def test_safe_filename_strips_unsafe_characters() -> None:
    assert safe_filename('a<b>c:d"e/f?.pdf') == "f_.pdf"


def test_allowed_url_rules() -> None:
    assert is_allowed_url("https://flk.npc.gov.cn/detail?id=1", ALLOWED)
    assert is_allowed_url("https://www.flk.npc.gov.cn/a", ALLOWED)
    assert not is_allowed_url("https://flk.npc.gov.cn.evil.com/a", ALLOWED)
    assert not is_allowed_url("http://127.0.0.1:5432/", ALLOWED)
    assert not is_allowed_url("http://localhost/", ALLOWED)
    assert not is_allowed_url("file:///etc/passwd", ALLOWED)
    assert not is_allowed_url("https://user:pass@flk.npc.gov.cn/a", ALLOWED)


def test_detect_source_site() -> None:
    assert detect_source_site("https://flk.npc.gov.cn/x") == "国家法律法规数据库"
    assert detect_source_site("https://rmfyalk.court.gov.cn/x") == "人民法院案例库"
    assert detect_source_site("https://wenshu.court.gov.cn/x") == "中国裁判文书网"
    assert detect_source_site("https://example.com/x") == "example.com"