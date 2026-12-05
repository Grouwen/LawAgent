from __future__ import annotations

import logging

from langchain_core.messages import message_chunk_to_message

from app.graph.state.agent_state import AgentState
from app.util.history import trim_history_by_turns

logger = logging.getLogger(__name__)


async def agent_node(state: AgentState, runtime) -> dict:
    # The system message always leads the list. It is built per call and never
    # stored in the checkpoint, so each turn sees the current time and memory.
    system_message = await runtime.prompt_builder.build_system_message()
    history = trim_history_by_turns(
        list(state.get("messages", [])),
        runtime.settings.agent_max_history_turns,
    )
    messages = [system_message, *history]

    llm = runtime.llm.bind_tools(runtime.tools)
    accumulated = None
    async for chunk in llm.astream(messages):
        accumulated = chunk if accumulated is None else accumulated + chunk

    if accumulated is None:
        raise RuntimeError("模型没有返回任何内容")

    response = message_chunk_to_message(accumulated)
    iterations = int(state.get("iterations", 0)) + 1
    logger.info(
        "agent 第 %s 轮：tool_calls=%s content_chars=%s",
        iterations,
        len(getattr(response, "tool_calls", []) or []),
        len(str(response.content or "")),
    )
    return {
        "messages": [response],
        "iterations": iterations,
    }