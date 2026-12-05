from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class SSEEvent:
    event: str
    data: dict[str, Any] = field(default_factory=dict)


def event(event_name: str, /, **data: Any) -> SSEEvent:
    return SSEEvent(event=event_name, data=data)