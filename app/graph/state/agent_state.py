from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    iterations: int
    user_id: str
    # One id per user turn; a resume after ask_user keeps it so token usage
    # booked before and after the question adds up to a single turn.
    turn_id: str