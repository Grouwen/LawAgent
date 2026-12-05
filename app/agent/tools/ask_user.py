from __future__ import annotations

import logging
from typing import Any

from langchain_core.tools import BaseTool, tool
from langgraph.types import interrupt
from pydantic import BaseModel, Field, field_validator, model_validator

logger = logging.getLogger(__name__)

MAX_QUESTIONS = 3
MAX_OPTIONS = 6


class AskUserInput(BaseModel):
    question: list[str] = Field(
        min_length=1,
        max_length=MAX_QUESTIONS,
        description=(
            "要问用户的问题，1-3 个。传字符串数组，一个元素一个问题；"
            "不要把多个问题用换行拼成一个字符串"
        ),
    )
    options: list[list[str]] | None = Field(
        default=None,
        description=(
            "与 question 一一对应的选项数组：第 i 个元素是第 i 个问题的选项，"
            f"每个问题最多 {MAX_OPTIONS} 个；没有选项的问题传空数组 []"
        ),
    )
    allow_free_text: bool = Field(default=True, description="是否允许用户自由输入")
    reason: str | None = Field(
        default=None,
        description="为什么需要问这些信息（可选，帮助用户理解）",
        max_length=500,
    )

    @field_validator("question", mode="before")
    @classmethod
    def _coerce_question(cls, value: Any) -> Any:
        # Older prompts may still send one string; accept it as a one-item list.
        # A string with several non-empty lines is the old "\n-joined questions"
        # shape and is split back into separate questions.
        if isinstance(value, str):
            lines = [line.strip() for line in value.splitlines() if line.strip()]
            return lines if len(lines) > 1 else [value]
        return value

    @field_validator("options", mode="before")
    @classmethod
    def _coerce_options(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            return [[value]]
        if not isinstance(value, list):
            return None
        if not value:
            return []
        if all(isinstance(item, str) for item in value):
            # A flat option list can only belong to a single question.
            return [value]
        return [
            [str(option) for option in item] if isinstance(item, (list, tuple)) else [str(item)]
            for item in value
        ]

    @model_validator(mode="after")
    def _align(self) -> AskUserInput:
        questions = [item.strip() for item in self.question if isinstance(item, str) and item.strip()]
        if not questions:
            raise ValueError("至少需要一个非空问题")
        self.question = questions[:MAX_QUESTIONS]

        supplied = self.options or []
        aligned: list[list[str]] = []
        for index in range(len(self.question)):
            options = supplied[index] if index < len(supplied) else []
            aligned.append([option.strip() for option in options if option and option.strip()][:MAX_OPTIONS])
        if len(supplied) > len(self.question):
            logger.warning(
                "ask_user 收到 %s 组选项但只有 %s 个问题，多余的选项已忽略",
                len(supplied),
                len(self.question),
            )
        self.options = aligned
        return self


def _format_answer(answer: Any, questions: list[str]) -> str:
    """The tool result the model reads after the user answers.

    A list is one answer per question and comes back numbered; a single string
    is the user's combined answer and is passed through unchanged.
    """
    value = answer
    if isinstance(value, dict):
        for key in ("answer", "answers", "value"):
            if key in value:
                value = value[key]
                break
    if isinstance(value, (list, tuple)):
        lines = ["用户回答："]
        for index, question in enumerate(questions, start=1):
            item = value[index - 1] if index - 1 < len(value) else ""
            lines.append(f"{index}. {question} → {str(item).strip()}")
        return "\n".join(lines)
    return str(value)


@tool(args_schema=AskUserInput)
async def ask_user(
    question: list[str],
    options: list[list[str]] | None = None,
    allow_free_text: bool = True,
    reason: str | None = None,
) -> str:
    """向用户提问并等待回答（支持一次问多个问题）。

    只在关键事实缺失、且会显著影响法律结论时使用。一次问 1-3 个关键问题：
    `question` 传字符串数组，`options` 传与之一一对应的字符串数组（没有选项的
    问题传 []）。不要用换行把多个问题拼成一个字符串，也不要用这个工具做寒暄
    或重复确认。用户回答后，你会收到一条包含各题答案的工具结果，然后继续分析。
    """
    normalized_options = [
        [option for option in (options[index] if options and index < len(options) else []) if option]
        for index in range(len(question))
    ]
    payload = {
        "kind": "ask_user",
        "question": list(question),
        "options": normalized_options,
        "allow_free_text": bool(allow_free_text),
        "reason": (reason or "").strip() or None,
    }
    answer = interrupt(payload)
    return _format_answer(answer, payload["question"])


def build_ask_user_tool() -> BaseTool:
    return ask_user