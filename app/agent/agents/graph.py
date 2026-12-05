from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from app.graph.context.runtime import AgentRuntime
from app.graph.nodes.agent import agent_node
from app.graph.nodes.routing import limit_node, route_after_agent
from app.graph.state.agent_state import AgentState


def build_legal_agent_graph(runtime: AgentRuntime, checkpointer: Any = None):
    builder = StateGraph(AgentState)

    async def call_agent(state: AgentState) -> dict:
        return await agent_node(state, runtime)

    async def call_limit(state: AgentState) -> dict:
        return await limit_node(state, runtime.settings.agent_max_iterations)

    def route(state: AgentState) -> str:
        return route_after_agent(state, runtime.settings.agent_max_iterations)

    builder.add_node("agent", call_agent)
    builder.add_node("tools", ToolNode(runtime.tools, handle_tool_errors=True))
    builder.add_node("limit", call_limit)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent",
        route,
        {"tools": "tools", "limit": "limit", END: END},
    )
    builder.add_edge("tools", "agent")
    builder.add_edge("limit", END)

    return builder.compile(checkpointer=checkpointer, name="legal_agent")