"""Opt-in: a real browser-use run, driven by a scripted model, traced through the
real BrowserService, browse tool and SSE stream. It starts Chromium and costs no
tokens — the sub-agent's model answers from a script.

    LAWAGENT_BROWSER_TEST=1 uv run pytest -q app/test/test_browser_trace_live.py

With Python in UTF-8 mode on a Chinese Windows, browser-use's own shutdown may
print a reader-thread UnicodeDecodeError (its PowerShell process check decodes
strictly): harmless, and not this project's code.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from app.agent.agents.graph import build_legal_agent_graph
from app.agent.tools.browse import build_browse_tool
from app.config.settings import Settings
from app.service.browse_trace import StepLineHandler
from app.service.browser_service import BrowserService
from app.service.chat_service import ChatService
from app.test.test_chat_stream import (
    FakePromptBuilder,
    FakeThreadRepository,
    FakeUsageRepository,
    ScriptedChatModel,
)

pytestmark = pytest.mark.skipif(
    not os.environ.get("LAWAGENT_BROWSER_TEST"),
    reason="需要启动真实 Chromium；设置 LAWAGENT_BROWSER_TEST=1 后运行",
)

# What the sub-agent's model asks the REPL to run, one cell per step.
CELLS = [
    "print('trace step one')",
    "print(cdp('Page.getFrameTree')['frameTree']['frame']['url'])",
    "1/0",
]
SCRIPTED_ANSWER = "脚本化模型：已读取页面，任务结束"


def _scripted_model() -> FunctionModel:
    calls = {"n": 0}

    def fake(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        index = min(calls["n"], len(CELLS))
        calls["n"] += 1
        if index == len(CELLS):
            return ModelResponse(parts=[TextPart(content=SCRIPTED_ANSWER)])
        return ModelResponse(parts=[ToolCallPart(tool_name="python", args={"code": CELLS[index]})])

    return FunctionModel(fake)


class _BrowseTaskPrompt:
    def build_browse_task(
        self,
        task: str,
        start_url: str | None = None,
        site: str | None = None,
    ) -> str:
        return task


async def test_real_browser_run_is_traced_live_through_the_sse_stream(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        browser_headless=True,
        browser_user_data_dir=tmp_path / "profile",
        agent_space_dir=tmp_path / "agent_space",
        browser_llm_model="scripted",
        browser_context_window=64000,
        browser_max_steps=6,
        browser_timeout_seconds=120,
    )
    browser = BrowserService(settings, _BrowseTaskPrompt())  # type: ignore[arg-type]
    browser._browser_llm = _scripted_model()  # the sub-agent never calls a real model
    checkpointer = InMemorySaver()
    usage_repo = FakeUsageRepository()
    try:
        await browser.start()
        assert browser.available, browser.error
        main_model = ScriptedChatModel(
            script=[
                {"type": "tool", "name": "browse", "args": {"task": "读取当前页面地址"}, "id": "call_browse"},
                {"type": "final", "content": "子代理已读取页面。"},
            ]
        )
        runtime = SimpleNamespace(
            settings=settings,
            llm=main_model,
            tools=[build_browse_tool(browser, settings)],
            prompt_builder=FakePromptBuilder(),
        )
        graph = build_legal_agent_graph(runtime, checkpointer=checkpointer)
        service = ChatService(
            graph, settings, checkpointer, usage_repo, FakeThreadRepository()
        )

        events = [item async for item in service.stream_chat("当前页面地址是什么？", thread_id="live")]
    finally:
        await browser.close()

    names = [item.event for item in events]
    start, end = names.index("tool_start"), names.index("tool_end")
    trace = [item.data for item in events if item.event == "browser_trace"]

    # Live: browser-use's own lines arrived while the browse call was still open.
    assert start < names.index("browser_trace") < end
    assert trace and all(item["run_id"] == events[start].data["run_id"] for item in trace)
    assert [item["seq"] for item in trace] == list(range(1, len(trace) + 1))
    logs = [item for item in trace if item["type"] == "log"]
    assert logs[0]["message"].startswith("Task: 读取当前页面地址")
    step_lines = [item for item in logs if "step" in item]
    assert [item["step"] for item in step_lines] == [1, 2, 3]
    assert step_lines[0]["message"] == "step 1: print('trace step one')"
    assert step_lines[2]["message"].endswith("-> ZeroDivisionError: division by zero")
    assert all(item["t"] >= 0 for item in logs)

    # After the run: one record per model response, with what the REPL returned.
    records = [item for item in trace if item["type"] == "step"]
    assert [item["step"] for item in records] == [1, 2, 3, 4]
    assert records[0]["ok"] is True and "trace step one" in records[0]["result"]
    assert records[0]["code"] == CELLS[0]
    assert records[1]["ok"] is True and records[1]["result"].strip()
    assert (records[2]["ok"], records[2]["error"]) == (False, "ZeroDivisionError: division by zero")
    # The record keeps what the REPL returned; `error` is only its exception line.
    assert records[2]["result"].startswith("Error: Traceback")
    assert records[2]["result"].rstrip().endswith("ZeroDivisionError: division by zero")
    assert records[3]["text"] == SCRIPTED_ANSWER
    assert records[0]["t"] is not None
    assert all(item["usage"]["total_tokens"] > 0 for item in records)

    done = [item for item in trace if item["type"] == "done"]
    assert len(done) == 1
    assert done[0]["status"] == "completed"
    assert done[0]["steps"] == 4
    assert done[0]["usage"]["requests"] == 4
    assert done[0]["usage"]["input_tokens"] == sum(item["usage"]["input_tokens"] for item in records)
    assert done[0]["trace_file"] and done[0]["trace_file"].startswith("browse_traces/browse_")

    # The saved file has the whole run, unclipped.
    saved = json.loads((tmp_path / "agent_space" / done[0]["trace_file"]).read_text(encoding="utf-8"))
    assert saved["task"] == "读取当前页面地址"
    assert [record["step"] for record in saved["step_records"]] == [1, 2, 3, 4]
    assert saved["logs"] and saved["text"] == SCRIPTED_ANSWER

    # The browse call itself is reported as before, plus its trace summary.
    tool_end = events[end].data
    assert (tool_end["name"], tool_end["success"]) == ("browse", True)
    assert tool_end["usage"]["component"] == "browser_llm"
    assert tool_end["usage"]["requests"] == 4
    assert usage_repo.records[0][0].browser_llm.requests == 4
    assert next(item for item in events if item.event == "done").data["finish_reason"] == "completed"

    # The run's hook on browser-use's logger is gone again.
    assert not any(
        isinstance(handler, StepLineHandler) for handler in logging.getLogger("browser_use").handlers
    )
