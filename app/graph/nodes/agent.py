from __future__ import annotations

import logging

from langchain_core.messages import message_chunk_to_message

from app.graph.state.agent_state import AgentState
from app.util.history import trim_history_by_turns
from app.util.images import find_image_ids, load_image_blocks, strip_image_markers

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

    await _expand_latest_images(messages, runtime.settings.uploads_dir)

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


async def _expand_latest_images(messages: list, uploads_dir) -> None:
    """Turn the current turn's [图片: id] markers into inline image blocks.

    Only the last human message is expanded: that is the turn whose upload the
    user just sent. Older turns keep their text markers — the model can fetch
    those images on demand through the read_image tool, so replays never carry
    stale image bytes in every call.
    """
    from langchain_core.messages import HumanMessage

    for message in reversed(messages):
        if not isinstance(message, HumanMessage):
            continue
        if not isinstance(message.content, str):
            return  # already multimodal or non-text; nothing to do
        image_ids = find_image_ids(message.content)
        if not image_ids:
            return
        blocks: list = []
        text = strip_image_markers(message.content)
        if text:
            blocks.append({"type": "text", "text": text})
        blocks.extend(await load_image_blocks(uploads_dir, image_ids))
        if blocks:
            message.content = blocks
        return
