from __future__ import annotations

import ipaddress
import re
from pathlib import Path
from urllib.parse import urlparse

_UNSAFE_FILENAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_SOURCE_SITE_MAP = {
    "flk.npc.gov.cn": "国家法律法规数据库",
    "rmfyalk.court.gov.cn": "人民法院案例库",
    "wenshu.court.gov.cn": "中国裁判文书网",
}


def resolve_under(root: Path, relative: str | Path) -> Path:
    """Resolve a user/tool supplied relative path and guarantee it stays under root."""
    raw = str(relative).strip().replace("\\", "/")
    if not raw:
        raise ValueError("路径不能为空")
    if raw.startswith("/") or re.match(r"^[A-Za-z]:", raw):
        raise ValueError("请使用相对于目录的路径，不能使用绝对路径")

    parts = [part for part in raw.split("/") if part not in ("", ".")]
    if any(part == ".." for part in parts):
        raise ValueError("路径不能包含 '..'")

    root_resolved = root.resolve()
    candidate = (root_resolved / Path(*parts)).resolve()
    if candidate != root_resolved and not candidate.is_relative_to(root_resolved):
        raise ValueError("路径越界，拒绝访问")
    return candidate


def safe_filename(name: str, default: str = "download", max_length: int = 120) -> str:
    name = (name or "").strip().replace("\\", "/").split("/")[-1]
    name = _UNSAFE_FILENAME.sub("_", name).strip(" .")
    if not name:
        name = default
    if len(name) > max_length:
        stem, dot, suffix = name.rpartition(".")
        if dot and len(suffix) <= 10:
            name = stem[: max_length - len(suffix) - 1] + "." + suffix
        else:
            name = name[:max_length]
    return name


def hostname_of(url: str) -> str:
    try:
        return (urlparse(url).hostname or "").lower().rstrip(".")
    except ValueError:
        return ""


def detect_source_site(url: str) -> str:
    host = hostname_of(url)
    for domain, label in _SOURCE_SITE_MAP.items():
        if host == domain or host.endswith("." + domain):
            return label
    return host or "未知来源"


def is_public_host(host: str) -> bool:
    host = (host or "").strip().lower().rstrip(".")
    if not host or host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
        return False
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return True
    return address.is_global


def is_allowed_url(url: str, allowed_domains: list[str]) -> bool:
    """Only http(s), no credentials, no IP/localhost, host matches the allowlist."""
    try:
        parsed = urlparse(url)
    except ValueError:
        return False

    if parsed.scheme not in {"http", "https"}:
        return False
    if parsed.username or parsed.password:
        return False

    host = (parsed.hostname or "").lower().rstrip(".")
    if not is_public_host(host):
        return False

    for domain in allowed_domains:
        domain = domain.strip().lower().strip(".")
        if not domain:
            continue
        if host == domain or host.endswith("." + domain):
            return True
    return False


def url_file_stem(url: str, default: str = "page") -> str:
    path = urlparse(url).path
    name = path.rstrip("/").split("/")[-1]
    stem = name.rsplit(".", 1)[0] if "." in name else name
    return safe_filename(stem or default, default=default, max_length=60)