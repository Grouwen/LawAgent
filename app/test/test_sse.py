from __future__ import annotations

from app.core.sse import format_sse
from app.schema.sse import event


def test_format_sse_keeps_chinese_readable() -> None:
    output = format_sse(event("token", content="合同成立"))
    assert output.startswith("event: token\n")
    assert "合同成立" in output
    assert output.endswith("\n\n")


def test_format_sse_serializes_nested_data() -> None:
    output = format_sse(event("tool_end", success=True, output={"a": 1}))
    assert '"success": true' in output
    assert '"a": 1' in output