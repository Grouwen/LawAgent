from __future__ import annotations

import re
from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

SHANGHAI = ZoneInfo("Asia/Shanghai")


def utc_now() -> datetime:
    return datetime.now(UTC)


def shanghai_now() -> datetime:
    return datetime.now(SHANGHAI)


def format_datetime(value: datetime | date | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        return value.astimezone(SHANGHAI).isoformat(timespec="seconds")
    return value.isoformat()


def format_date(value: date | None) -> str | None:
    return value.isoformat() if value else None


_DATE_PATTERN = re.compile(
    r"(?P<year>19\d{2}|20\d{2})\s*[-/.年]\s*(?P<month>1[0-2]|0?[1-9])"
    r"\s*[-/.月]\s*(?P<day>3[01]|[12]\d|0?[1-9])\s*日?"
)


def parse_flexible_date(value: str | date | None) -> date | None:
    """Parse ISO / 2024年1月2日 / 2024/1/2 and similar date strings."""
    if value is None or value == "":
        return None
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()

    text = str(value).strip()
    if not text or text in {"未注明", "未知", "不详", "-"}:
        return None

    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        pass

    match = _DATE_PATTERN.search(text)
    if not match:
        return None
    try:
        return date(
            int(match.group("year")),
            int(match.group("month")),
            int(match.group("day")),
        )
    except ValueError:
        return None


def current_date_text() -> str:
    now = shanghai_now()
    weekdays = "一二三四五六日"
    return f"{now:%Y-%m-%d}（星期{weekdays[now.weekday()]}）"


def current_datetime_text() -> str:
    return shanghai_now().strftime("%Y-%m-%d %H:%M:%S %Z")