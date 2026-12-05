from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.agent.tools import ask_user as ask_user_module
from app.agent.tools.ask_user import AskUserInput, _format_answer
from app.schema.chat import ResumeRequest


def test_a_single_string_becomes_a_one_item_question_list() -> None:
    parsed = AskUserInput(question="合同是什么时候签订的？", options=["2025 年", "2026 年"])
    assert parsed.question == ["合同是什么时候签订的？"]
    # A flat option list belongs to the single question.
    assert parsed.options == [["2025 年", "2026 年"]]


def test_newline_joined_questions_are_split_back_into_an_array() -> None:
    # The old shape joined multiple questions with newlines into one string.
    parsed = AskUserInput(question="合同是什么时候签订的？\n有没有书面合同？")
    assert parsed.question == ["合同是什么时候签订的？", "有没有书面合同？"]
    assert parsed.options == [[], []]


def test_options_are_aligned_one_group_per_question() -> None:
    parsed = AskUserInput(question=["q1", "q2"], options=[["A", "B"]])
    assert parsed.options == [["A", "B"], []]

    parsed = AskUserInput(question=["q1", "q2"], options=[["A"], ["C", "D"]])
    assert parsed.options == [["A"], ["C", "D"]]


def test_option_groups_are_trimmed_and_capped() -> None:
    parsed = AskUserInput(
        question=["  q1  ", "", "q2"],
        options=[[" A ", "", "B", "1", "2", "3", "4", "5", "6"], []],
    )
    assert parsed.question == ["q1", "q2"]
    assert parsed.options == [["A", "B", "1", "2", "3", "4"], []]


def test_an_empty_question_list_is_rejected() -> None:
    with pytest.raises(ValidationError):
        AskUserInput(question=["", "   "])
    with pytest.raises(ValidationError):
        AskUserInput(question=[])


def test_answers_are_numbered_per_question() -> None:
    assert _format_answer(["2026 年", "有"], ["签订时间？", "有书面合同吗？"]) == (
        "用户回答：\n1. 签订时间？ → 2026 年\n2. 有书面合同吗？ → 有"
    )
    assert _format_answer("合在一起回答", ["签订时间？"]) == "合在一起回答"
    assert _format_answer({"answers": ["2026 年"]}, ["签订时间？"]) == (
        "用户回答：\n1. 签订时间？ → 2026 年"
    )


async def test_tool_payload_and_tool_result(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    def fake_interrupt(payload: dict) -> list[str]:
        captured.update(payload)
        return ["A", "B"]

    monkeypatch.setattr(ask_user_module, "interrupt", fake_interrupt)
    result = await ask_user_module.ask_user.coroutine(
        question=["q1", "q2"],
        options=[["x", "y"], []],
        allow_free_text=True,
        reason="  ",
    )

    assert captured == {
        "kind": "ask_user",
        "question": ["q1", "q2"],
        "options": [["x", "y"], []],
        "allow_free_text": True,
        "reason": None,
    }
    assert result == "用户回答：\n1. q1 → A\n2. q2 → B"


def test_resume_request_accepts_one_answer_or_one_per_question() -> None:
    assert ResumeRequest(thread_id="t", answer="  2026 年  ").answer == "2026 年"
    assert ResumeRequest(thread_id="t", answer=["2026 年", "有"]).answer == ["2026 年", "有"]

    with pytest.raises(ValidationError):
        ResumeRequest(thread_id="t", answer="   ")
    with pytest.raises(ValidationError):
        ResumeRequest(thread_id="t", answer=[])
    with pytest.raises(ValidationError):
        ResumeRequest(thread_id="t", answer=["2026 年", "  "])