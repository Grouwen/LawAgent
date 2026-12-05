from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.util.history import trim_history_by_turns


def test_trim_history_keeps_last_turns_and_tool_pairs() -> None:
    messages = []
    for turn in range(4):
        messages.append(HumanMessage(content=f"user {turn}"))
        messages.append(
            AIMessage(
                content="",
                tool_calls=[{"name": "search", "args": {}, "id": f"call_{turn}"}],
            )
        )
        messages.append(
            ToolMessage(content="result", tool_call_id=f"call_{turn}", name="search")
        )
        messages.append(AIMessage(content=f"answer {turn}"))

    trimmed = trim_history_by_turns(messages, max_turns=2)
    assert isinstance(trimmed[0], HumanMessage)
    assert trimmed[0].content == "user 2"
    assert len(trimmed) == 8
    assert isinstance(trimmed[-1], AIMessage)


def test_trim_history_without_human_messages() -> None:
    messages = [AIMessage(content=f"a{i}") for i in range(10)]
    assert len(trim_history_by_turns(messages, max_turns=2)) == 4