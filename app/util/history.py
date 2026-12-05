from __future__ import annotations

from langchain_core.messages import AnyMessage, HumanMessage


def trim_history_by_turns(messages: list[AnyMessage], max_turns: int) -> list[AnyMessage]:
    """Keep the most recent N user turns, preserving tool-call/result pairs.

    A turn starts at a HumanMessage, so cutting at a turn boundary never leaves an
    orphaned ToolMessage behind.
    """
    if max_turns <= 0 or len(messages) <= 2:
        return messages

    human_indices = [index for index, message in enumerate(messages) if isinstance(message, HumanMessage)]
    if not human_indices:
        return messages[-(max_turns * 2) :]
    if len(human_indices) <= max_turns:
        return messages
    return messages[human_indices[-max_turns] :]