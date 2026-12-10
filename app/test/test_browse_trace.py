from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.messages import (
    BinaryContent,
    ModelRequest,
    ModelResponse,
    RequestUsage,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from app.service import browse_trace
from app.service.browse_trace import (
    BrowseTrace,
    cell_error,
    clipped,
    progress_digest,
    save_trace,
    steps_from_messages,
)

# What browser-use leaves in result.messages, shape for shape: a request per
# model response, each python cell's return in the request that follows it.
MESSAGES: list[Any] = [
    ModelRequest(parts=[UserPromptPart(content="打开站点并搜索")]),
    ModelResponse(
        parts=[
            ToolCallPart(
                tool_name="python",
                tool_call_id="c1",
                args={"code": "print('step one'); 1 + 1"},
            )
        ],
        usage=RequestUsage(input_tokens=51, output_tokens=9),
        model_name="fake",
    ),
    ModelRequest(
        parts=[
            ToolReturnPart(
                tool_name="python",
                tool_call_id="c1",
                content=["step one\n2", BinaryContent(data=b"\x89PNG", media_type="image/png")],
            )
        ]
    ),
    ModelResponse(
        parts=[ToolCallPart(tool_name="python", tool_call_id="c2", args={"code": "1/0"})],
        usage=RequestUsage(input_tokens=100, output_tokens=14, cache_read_tokens=30, cache_write_tokens=5),
    ),
    ModelRequest(
        parts=[
            ToolReturnPart(
                tool_name="python",
                tool_call_id="c2",
                content="Error: ZeroDivisionError: division by zero",
            )
        ]
    ),
    ModelResponse(
        parts=[TextPart(content="任务结束")],
        usage=RequestUsage(input_tokens=75, output_tokens=15),
        model_name="fake",
    ),
]


def test_steps_come_from_each_model_response_with_its_return() -> None:
    steps = steps_from_messages(MESSAGES)
    assert [step["step"] for step in steps] == [1, 2, 3]

    first = steps[0]
    assert first["code"] == "print('step one'); 1 + 1"
    # The screenshot in the return is binary: only the text is kept.
    assert first["result"] == "step one\n2"
    assert (first["ok"], first["error"], first["model"]) == (True, None, "fake")
    assert "outcome" not in first
    assert first["usage"] == {
        "input_tokens": 51,
        "output_tokens": 9,
        "cache_read_tokens": 0,
        "cache_creation_tokens": 0,
        "total_tokens": 60,
    }

    failed = steps[1]
    assert (failed["ok"], failed["error"]) == (False, "ZeroDivisionError: division by zero")
    # The tool returned normally (the cell raised), so there is no tool outcome.
    assert "outcome" not in failed
    # browser-use reports the uncached prompt and the cache apart; input adds them.
    assert failed["usage"]["input_tokens"] == 100 + 30 + 5
    assert failed["usage"]["total_tokens"] == 149

    assert steps[2]["text"] == "任务结束"
    assert steps[2]["code"] == ""
    assert steps_from_messages(None) == []


def test_live_step_lines_add_timing_and_stand_in_for_a_missing_return() -> None:
    messages = [
        ModelRequest(parts=[UserPromptPart(content="任务")]),
        MESSAGES[3],  # the 1/0 call
    ]
    steps = steps_from_messages(
        messages,
        {1: {"t": 0.9, "error": "ZeroDivisionError: division by zero"}},
    )
    assert steps[0]["t"] == 0.9
    # No tool return reached the transcript: the logged error is what is left.
    assert (steps[0]["ok"], steps[0]["error"]) == (False, "ZeroDivisionError: division by zero")

    # With a return in the transcript it wins over the log line.
    decided = steps_from_messages(
        MESSAGES, {2: {"t": 0.9, "error": "something the log said"}}
    )
    assert decided[1]["error"] == "ZeroDivisionError: division by zero"


def test_a_call_that_raised_comes_back_as_a_failed_return() -> None:
    # This pydantic-ai reports a tool that raised as a ToolReturnPart whose
    # outcome is not 'success', with the error as its content.
    messages = [
        ModelResponse(
            parts=[ToolCallPart(tool_name="python", tool_call_id="c9", args={"code": "while True: pass"})]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name="python",
                    tool_call_id="c9",
                    content="CellTimeout: the cell exceeded 120 s",
                    outcome="failed",
                )
            ]
        ),
        ModelResponse(
            parts=[ToolCallPart(tool_name="python", tool_call_id="c10", args={"code": "print(1)"})]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name="python",
                    tool_call_id="c10",
                    content="run it again",
                    outcome="retried",
                )
            ]
        ),
    ]
    first, second = steps_from_messages(messages)
    assert (first["ok"], first["outcome"], first["error"]) == (
        False,
        "failed",
        "CellTimeout: the cell exceeded 120 s",
    )
    assert (second["ok"], second["outcome"], second["error"]) == (False, "retried", "run it again")


def test_cell_error_is_what_browser_use_appends() -> None:
    assert cell_error("output\nError: boom") == "boom"
    assert cell_error("Error: boom") == "boom"
    assert cell_error("plain output") == ""
    # A cell that raised returns its traceback: the exception line names the error.
    traceback = (
        "Error: Traceback (most recent call last):\n"
        "  File \"<cell 3>\", line 1, in <module>\n"
        "ZeroDivisionError: division by zero"
    )
    assert cell_error(traceback) == "ZeroDivisionError: division by zero"
    assert cell_error("output\nError: \n") == ""


def test_clipped_trims_only_the_long_text_fields() -> None:
    step = {
        "step": 1,
        "t": 0.4,
        "ok": True,
        "code": "x" * 5000,
        "text": "y" * 5000,
        "result": "z" * 5000,
        "usage": {"input_tokens": 5000},
    }
    view = clipped(step)
    assert view["step"] == 1 and view["t"] == 0.4 and view["ok"] is True
    assert view["usage"] == {"input_tokens": 5000}
    assert [len(view[key]) for key in ("code", "text", "result")] == [2001, 1501, 1501]
    # The caller's record is left whole for the trace file.
    assert len(step["code"]) == 5000


def test_capture_forwards_browser_use_lines_live_and_restores_the_logger() -> None:
    seen: list[dict[str, Any]] = []
    trace = BrowseTrace(seen.append)
    browser_logger = logging.getLogger("browser_use")
    level_before, handlers_before = browser_logger.level, list(browser_logger.handlers)

    with trace.capture():
        logging.getLogger("browser_use.agent.service").warning("Task: 打开站点")
        logging.getLogger("browser_use.agent.loop").info("step 1: page.goto('https://flk.npc.gov.cn/')")
        logging.getLogger("browser_use.agent.loop").info("step 2: 1/0 -> ZeroDivisionError: division by zero")
        logging.getLogger("browser_use.agent.loop").debug("debug line")
        logging.getLogger("somewhere.else").info("not from browser-use")
        assert browser_logger.level == logging.INFO

    assert browser_logger.level == level_before
    assert browser_logger.handlers == handlers_before
    # The debug line is below INFO; the other logger is not browser-use's.
    assert [entry["message"] for entry in seen] == [
        "Task: 打开站点",
        "step 1: page.goto('https://flk.npc.gov.cn/')",
        "step 2: 1/0 -> ZeroDivisionError: division by zero",
    ]
    assert [entry["type"] for entry in seen] == ["log"] * 3
    assert seen[0]["level"] == "WARNING" and "step" not in seen[0]
    assert (seen[1]["step"], seen[1]["level"], seen[1]["logger"]) == (1, "INFO", "browser_use.agent.loop")
    assert all(entry["t"] >= 0 for entry in seen)

    live = trace.live_steps()
    assert live[1] == {"t": seen[1]["t"]}
    assert live[2] == {"t": seen[2]["t"], "error": "ZeroDivisionError: division by zero"}


def test_capture_lowers_a_quiet_logger_so_step_lines_still_appear() -> None:
    browser_logger = logging.getLogger("browser_use")
    previous = browser_logger.level
    seen: list[dict[str, Any]] = []
    try:
        browser_logger.setLevel(logging.WARNING)
        with BrowseTrace(seen.append).capture():
            logging.getLogger("browser_use.agent.loop").info("step 1: print(1)")
        assert browser_logger.level == logging.WARNING
    finally:
        browser_logger.setLevel(previous)
    assert [entry["step"] for entry in seen] == [1]


def test_a_failing_receiver_never_breaks_the_run() -> None:
    def broken(item: dict[str, Any]) -> None:
        raise RuntimeError("receiver gone")

    trace = BrowseTrace(broken)
    trace.send({"type": "log", "message": "step 1"})
    trace._on_record(
        logging.LogRecord("browser_use.agent.loop", logging.INFO, __file__, 1, "step %d: x", (1,), None)
    )
    assert [entry["step"] for entry in trace.logs] == [1]


def test_step_records_without_a_result_object_are_zero() -> None:
    [step] = steps_from_messages(
        [ModelResponse(parts=[ToolCallPart(tool_name="finish", tool_call_id="f1", args={"result": "ok"})])]
    )
    assert step["ok"] is True
    assert step["tools"] == ["finish"]
    assert step["usage"]["total_tokens"] == 0


async def test_save_trace_keeps_everything_and_reports_its_path(tmp_path: Path) -> None:
    records = steps_from_messages(MESSAGES)
    relative = await save_trace(
        tmp_path / "agent_space" / "browse_traces",
        tmp_path / "agent_space",
        {"task": "打开站点", "status": "completed", "step_records": records},
    )
    assert relative is not None
    assert relative.startswith("browse_traces/browse_") and relative.endswith(".json")
    saved = json.loads((tmp_path / "agent_space" / relative).read_text(encoding="utf-8"))
    assert saved["task"] == "打开站点"
    assert saved["created_at"]
    assert [step["code"] for step in saved["step_records"]] == [step["code"] for step in records]


async def test_save_trace_failure_is_reported_not_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def refuse(path: Path, text: str) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(browse_trace, "write_text_async", refuse)
    assert await save_trace(tmp_path, tmp_path, {"task": "x"}) is None


async def test_step_line_handler_swallows_a_broken_receiver() -> None:
    def broken(item: dict[str, Any]) -> None:
        raise RuntimeError("receiver gone")

    trace = BrowseTrace(broken)
    with trace.capture():
        await asyncio.to_thread(logging.getLogger("browser_use.agent.loop").info, "step 3: print(1)")
    assert [entry["step"] for entry in trace.logs] == [3]


def test_progress_digest_marks_success_and_failure_per_step() -> None:
    records = [
        {
            "step": 1,
            "ok": True,
            "error": None,
            "text": "打开国家法律法规数据库首页",
            "code": "await page.goto('https://flk.npc.gov.cn/')",
            "result": "打开 https://flk.npc.gov.cn/ 成功",
        },
        {
            "step": 2,
            "ok": False,
            "error": "Traceback (most recent call last):\n  at page.goto\nTimeoutError: navigation timed out",
            "code": "await page.goto('https://flk.npc.gov.cn/detail')",
            "text": "",
            "result": "",
        },
    ]
    lines = progress_digest(records)
    assert len(lines) == 2
    assert lines[0].startswith("步骤1 成功") and "打开国家法律法规数据库首页" in lines[0]
    assert "访问：https://flk.npc.gov.cn/" in lines[0]
    assert lines[1].startswith("步骤2 失败：TimeoutError: navigation timed out")


def test_progress_digest_keeps_only_the_last_steps() -> None:
    records = [{"step": n, "ok": True, "text": f"第{n}步", "code": "", "result": ""} for n in range(1, 21)]
    lines = progress_digest(records, max_steps=3)
    assert [line.split("｜")[0] for line in lines] == ["步骤18 成功", "步骤19 成功", "步骤20 成功"]
