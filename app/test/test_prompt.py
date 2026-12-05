from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessageChunk, HumanMessage, SystemMessage

from app.agent.core.prompt import PromptBuilder
from app.config.settings import Settings
from app.graph.nodes.agent import agent_node


class _Skills:
    def index_text(self) -> str:
        return "（未发现技能）"


class _Memory:
    async def read_core(self) -> str:
        return "（暂无长期记忆）"


def _settings(tmp_path: Path | None = None) -> Settings:
    values: dict[str, object] = {"browser_context_window": 64000}
    if tmp_path is not None:
        values["agent_doc_path"] = tmp_path / "Agent.md"
    return Settings(_env_file=None, **values)


async def test_agent_doc_is_the_first_block_of_the_system_message() -> None:
    builder = PromptBuilder(_settings(), _Skills(), _Memory())  # type: ignore[arg-type]
    message = await builder.build_system_message()

    assert isinstance(message, SystemMessage)
    assert isinstance(message.content, list)
    assert len(message.content) == 2
    first, second = message.content
    assert first["type"] == "text"
    assert second["type"] == "text"
    # The runtime description leads; the behavior rules follow.
    assert first["text"].startswith("# 运行环境说明")
    assert "一轮对话怎样进行" in first["text"]
    assert second["text"].startswith("你是「法律咨询助手」")
    assert "当前时间" in second["text"]
    assert "可用技能" in second["text"]


def test_a_missing_agent_doc_fails_at_startup(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="运行环境说明不存在"):
        PromptBuilder(_settings(tmp_path), _Skills(), _Memory())  # type: ignore[arg-type]


def test_an_empty_agent_doc_fails_at_startup(tmp_path: Path) -> None:
    (tmp_path / "Agent.md").write_text("  \n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="运行环境说明为空"):
        PromptBuilder(_settings(tmp_path), _Skills(), _Memory())  # type: ignore[arg-type]


class _Prompt:
    async def build_system_message(self) -> SystemMessage:
        return SystemMessage(
            content=[
                {"type": "text", "text": "# 运行环境说明"},
                {"type": "text", "text": "你是测试助手。"},
            ]
        )


class _RecordingModel:
    def __init__(self) -> None:
        self.received: list[list[object]] = []

    def bind_tools(self, tools: object) -> _RecordingModel:
        return self

    async def astream(self, messages: list[object]):
        self.received.append(list(messages))
        yield AIMessageChunk(content="好")


async def test_the_system_message_leads_the_messages_sent_to_the_model() -> None:
    model = _RecordingModel()
    runtime = SimpleNamespace(
        settings=_settings(),
        llm=model,
        tools=[],
        prompt_builder=_Prompt(),
    )
    state = {
        "messages": [HumanMessage(content="问题")],
        "iterations": 0,
        "user_id": "default",
        "turn_id": "t",
    }

    await agent_node(state, runtime)

    sent = model.received[0]
    assert isinstance(sent[0], SystemMessage)
    assert sent[0].content[0]["text"] == "# 运行环境说明"
    assert isinstance(sent[1], HumanMessage)