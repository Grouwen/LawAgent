from __future__ import annotations

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END

from app.graph.state.agent_state import AgentState


def route_after_agent(state: AgentState, max_iterations: int) -> str:
    last = state["messages"][-1] if state.get("messages") else None
    tool_calls = getattr(last, "tool_calls", None) or []
    if not tool_calls:
        return END
    if int(state.get("iterations", 0)) >= max_iterations:
        return "limit"
    return "tools"


async def limit_node(state: AgentState, max_iterations: int) -> dict:
    """Resolve pending tool calls before ending, so the next turn has valid history."""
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
    notice = AIMessage(
        content=(
            f"本轮工具调用已达到上限（{max_iterations} 次）。我已停止继续检索，"
            "以免无限循环。请基于目前掌握的信息给出阶段性结论，并明确列出仍需核实的事实或法条；"
            "你也可以缩小问题范围后继续追问。"
        )
    )
    return {"messages": [*tool_messages, notice]}