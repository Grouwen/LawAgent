from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, message_chunk_to_message
from langgraph.graph import END

from app.graph.state.agent_state import AgentState
from app.util.history import trim_history_by_turns

logger = logging.getLogger(__name__)

_LIMIT_PROMPT = (
    "本轮工具循环轮次已经达到上限，不能再调用任何工具。请立即基于目前已经获得的信息，"
    "给用户一个阶段性回答，必须包含：\n"
    "1. 现在可以确定的结论；\n"
    "2. 对应的法律依据（只引用工具结果中已有的 [S-xxxxxxxx] 标记）；\n"
    "3. 主要风险、例外和不确定之处；\n"
    "4. 建议用户接下来做什么；\n"
    "5. 仍需核实的事实或法条。\n"
    "明确区分已核实和未核实的内容，不要假装信息完整，也不要再发起检索。"
)


def route_after_agent(state: AgentState, max_iterations: int) -> str:
    last = state["messages"][-1] if state.get("messages") else None
    tool_calls = getattr(last, "tool_calls", None) or []
    if not tool_calls:
        return END
    if int(state.get("iterations", 0)) >= max_iterations:
        return "limit"
    return "tools"


async def limit_node(state: AgentState, runtime: Any) -> dict:
    """End a run that hit the tool-call cap with a model-written summary.

    The pending tool calls are resolved first so the history stays valid. Then
    the model is called once without tools and asked to summarize what it has;
    the old behavior returned a fixed notice that read like an instruction to
    the model, which is what users saw instead of an answer.
    """
    max_iterations = runtime.settings.agent_max_iterations
    last = state["messages"][-1]
    tool_messages: list[ToolMessage] = []
    for call in getattr(last, "tool_calls", []) or []:
        tool_messages.append(
            ToolMessage(
                content="未执行：本轮工具调用次数已达上限。",
                tool_call_id=str(call.get("id") or ""),
                name=str(call.get("name") or "unknown"),
            )
        )

    history = trim_history_by_turns(
        [*state["messages"], *tool_messages],
        runtime.settings.agent_max_history_turns,
    )
    messages = [
        await runtime.prompt_builder.build_system_message(),
        *history,
        HumanMessage(content=_LIMIT_PROMPT),
    ]

    try:
        accumulated = None
        # Unbound model: this call must produce text, not another tool call.
        async for chunk in runtime.llm.astream(messages):
            accumulated = chunk if accumulated is None else accumulated + chunk
        if accumulated is None:
            raise RuntimeError("模型没有返回任何内容")
        response = message_chunk_to_message(accumulated)
        if not _text_of(response.content).strip():
            raise RuntimeError("模型没有生成阶段性总结")
        logger.info("工具调用达到上限，已生成阶段性总结：thread=%s", state.get("turn_id"))
        return {"messages": [*tool_messages, response]}
    except Exception:
        logger.exception("工具调用达到上限后生成总结失败")
        fallback = AIMessage(
            content=(
                f"本轮工具循环已经达到上限（{max_iterations} 轮），我没能生成完整的阶段性总结。"
                "已经获取的材料仍保留在会话里。你可以缩小到一个具体问题后继续追问，"
                "或者告诉我你最希望先确认哪一点。"
            )
        )
        return {"messages": [*tool_messages, fallback]}


def _text_of(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") in {
                "text",
                "input_text",
                "output_text",
            }:
                parts.append(str(block.get("text") or ""))
        return "".join(parts)
    return str(content)