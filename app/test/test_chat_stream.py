from __future__ import annotations

import asyncio
import copy
import json
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessageChunk, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.agents.graph import build_legal_agent_graph
from app.agent.tools.ask_user import build_ask_user_tool
from app.agent.tools.browse import build_browse_tool
from app.config.settings import Settings
from app.schema.document import BrowseResult
from app.schema.usage import TokenUsage, TurnUsage, empty_components
from app.service.chat_service import ChatService
from app.util.tokens import estimate_tokens

SOURCE = {
    "source_id": "S-1a2b3c4d",
    "title": "《中华人民共和国民法典》",
    "source_url": "https://flk.npc.gov.cn/detail/a",
    "doc_type": "law",
    "source_site": "国家法律法规数据库",
    "article_number": "第四百六十九条",
    "effective_date": "2021-01-01",
    "fetched_at": "2026-12-04T12:00:00+08:00",
}

# What an Anthropic-compatible gateway streams: a prompt pre-count first, the
# billed prompt size and the output count in the final block.
GATEWAY_USAGE = [
    {"input_tokens": 93, "output_tokens": 0, "total_tokens": 93},
    {"input_tokens": 40, "output_tokens": 12, "total_tokens": 52},
]


class ScriptedChatModel(BaseChatModel):
    script: list[dict[str, Any]]
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedChatModel:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise NotImplementedError

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        step = self.script[self.calls]
        self.calls += 1
        if step["type"] == "error":
            raise RuntimeError("boom")
        metadata = {"model_name": "scripted-model"}
        blocks = step.get("usage_stream", [])
        if step.get("thinking"):
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content=[{"type": "thinking", "thinking": step["thinking"]}]
                )
            )
        if step.get("reasoning_content"):
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    additional_kwargs={"reasoning_content": step["reasoning_content"]},
                )
            )

        def usage_chunk(usage: dict[str, Any]) -> ChatGenerationChunk:
            return ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    usage_metadata=dict(usage),
                    response_metadata=metadata,
                )
            )

        for usage in blocks[:-1]:
            yield usage_chunk(usage)
        if step["type"] == "tool":
            chunk = AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {
                        "name": step["name"],
                        "args": json.dumps(step["args"], ensure_ascii=False),
                        "id": step["id"],
                        "index": 0,
                    }
                ],
                response_metadata=metadata,
            )
        else:
            chunk = AIMessageChunk(content=step["content"], response_metadata=metadata)
        yield ChatGenerationChunk(message=chunk)
        if step["type"] == "stream_error":
            raise RuntimeError("stream broke")
        if blocks:
            yield usage_chunk(blocks[-1])


@tool("search_law_library", response_format="content_and_artifact")
async def fake_search_law(query: str) -> tuple[str, list[Document]]:
    """测试用检索工具。"""
    return (
        "【来源 S-1a2b3c4d】《中华人民共和国民法典》第四百六十九条",
        [Document(page_content="合同可以采用书面形式。", metadata=SOURCE)],
    )


class FakePromptBuilder:
    async def build_system_prompt(self) -> str:
        return "你是测试助手。"

    async def build_system_message(self) -> SystemMessage:
        return SystemMessage(content=[{"type": "text", "text": "你是测试助手。"}])


class FakeUsageRepository:
    def __init__(self) -> None:
        self.records: list[tuple[TurnUsage, str]] = []
        self.message_ids: list[str | None] = []

    async def record_turn(
        self,
        usage: TurnUsage,
        phase: str = "completed",
        message_id: str | None = None,
    ) -> int:
        if message_id is not None:
            # The real repository backfills rows written before the answer existed.
            for index, (turn, _) in enumerate(self.records):
                if (
                    turn.thread_id == usage.thread_id
                    and turn.turn_id == usage.turn_id
                    and self.message_ids[index] is None
                ):
                    self.message_ids[index] = message_id
        self.records.append((copy.deepcopy(usage), phase))
        self.message_ids.append(message_id)
        return 3

    async def get_message_usage(self, thread_id: str) -> dict[str, dict[str, Any]]:
        by_message: dict[str, dict[str, Any]] = {}
        for (turn, _), message_id in zip(self.records, self.message_ids):
            if not message_id or turn.thread_id != thread_id:
                continue
            entry = by_message.setdefault(
                message_id,
                {"turn_id": turn.turn_id, "components": empty_components()},
            )
            for name, component in turn.components():
                entry["components"][name].add(copy.deepcopy(component))

        result: dict[str, dict[str, Any]] = {}
        for message_id, entry in by_message.items():
            components = entry["components"]
            total = TokenUsage()
            for component in components.values():
                total.add(component)
            total.model = None
            result[message_id] = {
                "turn_id": entry["turn_id"],
                "main_llm": components["main_llm"].to_dict(),
                "browser_llm": components["browser_llm"].to_dict(),
                "embedding": components["embedding"].to_dict(),
                "total": total.to_dict(),
                "embedding_estimated": components["embedding"].estimated,
            }
        return result


class FakeThreadRepository:
    """In-memory stand-in for ThreadRepository, following the same contract."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}
        self.started: list[tuple[str, str, str | None]] = []
        self.finished: list[tuple[str, str | None, bool]] = []
        self.synced = 0
        self.deleted: list[str] = []

    async def start_turn(self, thread_id: str, user_id: str, title: str | None) -> None:
        self.started.append((thread_id, user_id, title))
        row = self.rows.setdefault(
            thread_id,
            {
                "thread_id": thread_id,
                "user_id": user_id,
                "title": title,
                "preview": None,
                "turns": 0,
                "pending": False,
            },
        )
        row["user_id"] = user_id
        row["title"] = row["title"] or title
        row["turns"] += 1
        row["pending"] = False

    async def finish_turn(
        self, thread_id: str, preview: str | None = None, pending: bool = False
    ) -> None:
        self.finished.append((thread_id, preview, pending))
        row = self.rows.setdefault(
            thread_id,
            {
                "thread_id": thread_id,
                "user_id": None,
                "title": None,
                "preview": None,
                "turns": 0,
                "pending": False,
            },
        )
        row["preview"] = preview or row["preview"]
        row["pending"] = pending

    async def list_threads(
        self, limit: int = 50, offset: int = 0, user_id: str | None = None
    ) -> tuple[list[dict[str, Any]], int]:
        rows = [
            dict(row)
            for row in self.rows.values()
            if user_id is None or row.get("user_id") == user_id
        ]
        return rows[offset : offset + limit], len(rows)

    async def sync_from_checkpoints(self, limit: int = 200) -> int:
        self.synced += 1
        return 0

    async def update_details(
        self,
        thread_id: str,
        *,
        title: str,
        preview: str | None,
        turns: int,
        pending: bool,
    ) -> None:
        row = self.rows.get(thread_id)
        if row is not None and row.get("title") is None:
            row.update(title=title, preview=preview, turns=turns, pending=pending)

    async def delete(self, thread_id: str) -> None:
        self.deleted.append(thread_id)
        self.rows.pop(thread_id, None)


def _build_service(
    script: list[dict[str, Any]],
    tools: list[Any],
    thread_repo: FakeThreadRepository | None = None,
    settings: Settings | None = None,
) -> tuple[ChatService, FakeUsageRepository, FakeThreadRepository]:
    settings = settings or Settings(
        _env_file=None, agent_max_iterations=12, browser_context_window=64000
    )
    runtime = SimpleNamespace(
        settings=settings,
        llm=ScriptedChatModel(script=script),
        tools=tools,
        prompt_builder=FakePromptBuilder(),
    )
    checkpointer = InMemorySaver()
    graph = build_legal_agent_graph(runtime, checkpointer=checkpointer)
    usage_repo = FakeUsageRepository()
    thread_repo = thread_repo or FakeThreadRepository()
    service = ChatService(graph, settings, checkpointer, usage_repo, thread_repo)
    return service, usage_repo, thread_repo


async def test_chat_stream_interrupt_and_citations() -> None:
    service, usage_repo, thread_repo = _build_service(
        [
            {
                "type": "tool",
                "name": "search_law_library",
                "args": {"query": "合同形式"},
                "id": "call_1",
                "usage_stream": GATEWAY_USAGE,
            },
            {
                "type": "tool",
                "name": "ask_user",
                "args": {
                    "question": ["合同是什么时候签订的？"],
                    "options": [["2025 年", "2026 年"]],
                },
                "id": "call_2",
                "usage_stream": GATEWAY_USAGE,
            },
            {"type": "final", "content": "合同可以采用书面形式[S-1a2b3c4d]。", "usage_stream": GATEWAY_USAGE},
        ],
        [build_ask_user_tool(), fake_search_law],
    )

    first = [item async for item in service.stream_chat("口头合同有效吗？", thread_id="t1")]
    events = [item.event for item in first]
    assert "thread" in events
    assert "tool_end" in events
    search_end = next(
        item for item in first if item.event == "tool_end" and item.data["name"] == "search_law_library"
    )
    assert search_end.data["success"] is True
    assert search_end.data["sources_added"] == 1
    # The retrieval query is embedded once; with no usage API that call is estimated.
    assert search_end.data["usage"]["component"] == "embedding"
    assert search_end.data["usage"]["requests"] == 1
    assert search_end.data["usage"]["estimated"] is True

    question = next(item for item in first if item.event == "question")
    assert question.data["kind"] == "ask_user"
    assert question.data["interrupt_id"]
    # One question is still an array; options are per question.
    assert question.data["question"] == ["合同是什么时候签订的？"]
    assert question.data["options"] == [["2025 年", "2026 年"]]
    done = next(item for item in first if item.event == "done")
    assert done.data["interrupted"] is True
    # The list can show "waiting for your answer" across a page reload.
    assert thread_repo.rows["t1"]["pending"] is True

    turn_id = next(item for item in first if item.event == "thread").data["turn_id"]
    assert question.data["turn_id"] == turn_id
    assert done.data["turn_id"] == turn_id

    usage = next(item for item in first if item.event == "usage")
    assert usage.data["turn_id"] == turn_id
    # Two model requests before the question; the later usage block wins.
    main = usage.data["main_llm"]
    assert (main["input_tokens"], main["output_tokens"], main["requests"]) == (80, 24, 2)
    assert main["estimated"] is False
    assert main["model"] == "scripted-model"
    embedding = usage.data["embedding"]
    assert embedding["input_tokens"] > 0
    assert embedding["estimated"] is True
    assert usage.data["embedding_estimated"] is True
    assert usage.data["total"]["total_tokens"] == 104 + embedding["input_tokens"]
    assert usage.data["browser_llm"]["requests"] == 0

    assert [(turn.turn_id, phase) for turn, phase in usage_repo.records] == [(turn_id, "interrupted")]

    second = [
        item
        async for item in service.stream_resume(
            thread_id="t1",
            answer="2026 年 1 月",
            interrupt_id=question.data["interrupt_id"],
        )
    ]
    final = next(item for item in second if item.event == "final")
    assert final.data["content"] == "合同可以采用书面形式[1]。"
    assert final.data["turn_id"] == turn_id
    citations = next(item for item in second if item.event == "citations")
    assert citations.data["sources"][0]["source_id"] == "S-1a2b3c4d"
    assert citations.data["sources"][0]["index"] == 1
    assert next(item for item in second if item.event == "done").data["finish_reason"] == "completed"

    # The answer resumes the same user turn, so its usage is booked under the same id.
    resumed = next(item for item in second if item.event == "usage")
    assert resumed.data["turn_id"] == turn_id
    assert resumed.data["main_llm"]["requests"] == 1
    ask_end = next(
        item for item in second if item.event == "tool_end" and item.data["name"] == "ask_user"
    )
    assert "usage" not in ask_end.data
    assert [phase for _, phase in usage_repo.records] == ["interrupted", "completed"]
    booked = [turn for turn, _ in usage_repo.records]
    assert sum(turn.main_llm.total_tokens for turn in booked) == 104 + 52

    # The conversation list knows the thread and when it last changed.
    assert thread_repo.started == [("t1", "default", "口头合同有效吗？")]
    assert thread_repo.finished == [
        ("t1", None, True),
        # The preview is list-friendly: citation markers dropped.
        ("t1", "合同可以采用书面形式。", False),
    ]

    # Reloading the page replays the answer exactly as it was streamed: the
    # numeric markers are re-derived from the checkpoint's stable source ids.
    state = await service.get_thread_state("t1")
    assistant = [message for message in state.messages if message.role == "assistant"]
    assert assistant[-1].content == "合同可以采用书面形式[1]。"
    assert assistant[-1].sources is not None
    assert assistant[-1].sources[0]["source_id"] == "S-1a2b3c4d"
    assert assistant[-1].sources[0]["index"] == 1
    assert assistant[-1].sources[0]["marker"] == "[1]"
    assert assistant[-1].sources[0]["source_url"] == "https://flk.npc.gov.cn/detail/a"
    assert all(message.sources is None for message in state.messages if message.role != "assistant")

    # The answer carries the whole turn: both model calls before ask_user and
    # the one after the answer, all booked under the same message id.
    history_usage = assistant[-1].usage
    assert history_usage is not None
    assert history_usage["turn_id"] == turn_id
    assert history_usage["main_llm"]["requests"] == 3
    assert history_usage["main_llm"]["total_tokens"] == 156
    assert history_usage["embedding"]["requests"] == 1
    assert history_usage["embedding_estimated"] is True
    assert history_usage["total"]["total_tokens"] == 156 + history_usage["embedding"]["total_tokens"]
    assert usage_repo.message_ids == [assistant[-1].message_id] * 2

    listing = await service.list_threads()
    assert listing.total == 1
    [summary] = listing.threads
    assert (summary.thread_id, summary.title, summary.turns, summary.pending) == (
        "t1",
        "口头合同有效吗？",
        1,
        False,
    )
    assert summary.preview == "合同可以采用书面形式。"


async def test_ask_user_carries_multiple_questions_and_numbered_answers() -> None:
    service, _, _ = _build_service(
        [
            {
                "type": "tool",
                "name": "ask_user",
                "args": {
                    "question": ["合同是什么时候签订的？", "有没有书面合同？"],
                    "options": [["2025 年", "2026 年"], ["有", "没有"]],
                },
                "id": "call_multi",
            },
            {"type": "final", "content": "明白了。"},
        ],
        [build_ask_user_tool()],
    )

    first = [item async for item in service.stream_chat("合同有效吗？", thread_id="tm")]
    question = next(item for item in first if item.event == "question")
    assert question.data["question"] == ["合同是什么时候签订的？", "有没有书面合同？"]
    assert question.data["options"] == [["2025 年", "2026 年"], ["有", "没有"]]

    second = [
        item
        async for item in service.stream_resume(
            thread_id="tm",
            answer=["2026 年", "有"],
            interrupt_id=question.data["interrupt_id"],
        )
    ]
    assert next(item for item in second if item.event == "done").data["finish_reason"] == "completed"

    # The model receives each answer next to its question, not one flat blob.
    state = await service.get_thread_state("tm")
    tool_message = next(
        message for message in state.messages if message.role == "tool" and message.tool_name == "ask_user"
    )
    assert tool_message.content == (
        "用户回答：\n"
        "1. 合同是什么时候签订的？ → 2026 年\n"
        "2. 有没有书面合同？ → 有"
    )


async def test_streams_thinking_before_the_answer() -> None:
    service, _, _ = _build_service(
        [
            {
                "type": "final",
                "content": "答案。",
                "thinking": "先确认合同形式，再判断效力。",
            }
        ],
        [build_ask_user_tool()],
    )

    events = [item async for item in service.stream_chat("合同有效吗？", thread_id="tthink")]
    thinking = next(item for item in events if item.event == "thinking")
    assert thinking.data == {"content": "先确认合同形式，再判断效力。", "segment": 0}

    final = next(item for item in events if item.event == "final")
    assert final.data["content"] == "答案。"
    # Thinking is live-only and never leaks into the visible answer or tokens.
    assert all(
        "先确认合同形式" not in item.data.get("content", "")
        for item in events
        if item.event in {"token", "final"}
    )

    state = await service.get_thread_state("tthink")
    assistant = [message for message in state.messages if message.role == "assistant"]
    assert assistant[-1].content == "答案。"


async def test_streams_openai_style_reasoning_content() -> None:
    service, _, _ = _build_service(
        [
            {
                "type": "final",
                "content": "答案。",
                "reasoning_content": "先查法条。",
            }
        ],
        [build_ask_user_tool()],
    )

    events = [item async for item in service.stream_chat("合同有效吗？", thread_id="tthink2")]
    thinking = next(item for item in events if item.event == "thinking")
    assert thinking.data["content"] == "先查法条。"


async def test_iteration_limit_generates_a_summary_instead_of_a_notice() -> None:
    settings = Settings(
        _env_file=None, agent_max_iterations=2, browser_context_window=64000
    )
    service, usage_repo, _ = _build_service(
        [
            {"type": "tool", "name": "search_law_library", "args": {"query": "A"}, "id": "c1"},
            {"type": "tool", "name": "search_law_library", "args": {"query": "B"}, "id": "c2"},
            {
                "type": "final",
                "content": "阶段性总结：根据已有条文[S-1a2b3c4d]，先给出可确定的结论。",
            },
        ],
        [fake_search_law],
        settings=settings,
    )

    events = [item async for item in service.stream_chat("遗产怎么分？", thread_id="tlimit")]
    final = next(item for item in events if item.event == "final")

    assert final.data["content"].startswith("阶段性总结")
    assert "本轮工具调用已达到上限" not in final.data["content"]
    # The summary is a real model call: two agent calls plus the limit call.
    usage = next(item for item in events if item.event == "usage")
    assert usage.data["main_llm"]["requests"] == 3
    assert usage_repo.records[-1][0].main_llm.requests == 3


async def test_iteration_limit_falls_back_when_the_summary_call_fails() -> None:
    settings = Settings(
        _env_file=None, agent_max_iterations=2, browser_context_window=64000
    )
    service, _, _ = _build_service(
        [
            {"type": "tool", "name": "search_law_library", "args": {"query": "A"}, "id": "c1"},
            {"type": "tool", "name": "search_law_library", "args": {"query": "B"}, "id": "c2"},
            {"type": "error"},
        ],
        [fake_search_law],
        settings=settings,
    )

    events = [item async for item in service.stream_chat("遗产怎么分？", thread_id="tlimit2")]
    final = next(item for item in events if item.event == "final")
    assert "没能生成完整的阶段性总结" in final.data["content"]


async def test_history_numbers_citations_per_turn() -> None:
    @tool("search_law_library", response_format="content_and_artifact")
    async def search_by_query(query: str) -> tuple[str, list[Document]]:
        """测试用检索工具。"""
        source_id = "S-aaaaaaa1" if query == "A" else "S-bbbbbbb2"
        metadata = {
            **SOURCE,
            "source_id": source_id,
            "title": f"来源{query}",
            "source_url": f"https://flk.npc.gov.cn/{query}",
        }
        return f"【来源 {source_id}】", [Document(page_content="...", metadata=metadata)]

    service, _, _ = _build_service(
        [
            {
                "type": "tool",
                "name": "search_law_library",
                "args": {"query": "A"},
                "id": "call_a",
            },
            {"type": "final", "content": "第一轮结论[S-aaaaaaa1]。"},
            {
                "type": "tool",
                "name": "search_law_library",
                "args": {"query": "B"},
                "id": "call_b",
            },
            {"type": "final", "content": "第二轮结论[S-bbbbbbb2]。"},
        ],
        [search_by_query],
    )

    _ = [item async for item in service.stream_chat("第一问", thread_id="t9")]
    _ = [item async for item in service.stream_chat("第二问", thread_id="t9")]

    state = await service.get_thread_state("t9")
    assistant = [message for message in state.messages if message.role == "assistant"]
    assert [message.content for message in assistant] == [
        "第一轮结论[1]。",
        "第二轮结论[1]。",
    ]
    # Each turn's numbering restarts: the second source is [1], not [2].
    assert [message.sources[0]["source_id"] for message in assistant] == [
        "S-aaaaaaa1",
        "S-bbbbbbb2",
    ]
    assert all(len(message.sources) == 1 for message in assistant)

    # A thread adopted from the checkpoints (no catalogue title) is filled in
    # from its state when listed.
    thread_repo = service.thread_repo
    thread_repo.rows["t9"].update(title=None, preview=None, turns=0, pending=False)
    listing = await service.list_threads()
    [summary] = [item for item in listing.threads if item.thread_id == "t9"]
    assert (summary.title, summary.preview, summary.turns, summary.pending) == (
        "第一问",
        "第二轮结论。",
        2,
        False,
    )
    assert thread_repo.rows["t9"]["title"] == "第一问"


async def test_chat_stream_estimates_llm_usage_when_model_reports_none() -> None:
    service, usage_repo, _ = _build_service(
        [{"type": "final", "content": "合同可以采用书面形式。"}],
        [build_ask_user_tool()],
    )
    events = [item async for item in service.stream_chat("口头合同有效吗？", thread_id="t2")]
    main = next(item for item in events if item.event == "usage").data["main_llm"]
    assert main["estimated"] is True
    assert main["requests"] == 1
    assert main["input_tokens"] > 0
    assert main["output_tokens"] > 0
    assert usage_repo.records[0][1] == "completed"


async def test_chat_stream_books_usage_before_failing() -> None:
    service, usage_repo, _ = _build_service(
        [
            {
                "type": "tool",
                "name": "search_law_library",
                "args": {"query": "合同形式"},
                "id": "call_1",
                "usage_stream": GATEWAY_USAGE,
            },
            {"type": "error"},
        ],
        [fake_search_law],
    )
    events = [item async for item in service.stream_chat("口头合同有效吗？", thread_id="t3")]
    done = next(item for item in events if item.event == "done")
    assert done.data["finish_reason"] == "error"
    usage = next(item for item in events if item.event == "usage")
    assert usage.data["main_llm"]["requests"] == 1
    assert [(turn.main_llm.total_tokens, phase) for turn, phase in usage_repo.records] == [(52, "error")]
    # No final answer: nothing to attach the usage to in history.
    assert usage_repo.message_ids == [None]


async def test_chat_stream_estimates_a_request_cut_short_mid_stream() -> None:
    # The endpoint bills a request that was streaming when it broke, but its
    # usage block only arrives at the end: estimate from what was sent and streamed.
    service, usage_repo, _ = _build_service(
        [{"type": "stream_error", "content": "合同可以"}], [build_ask_user_tool()]
    )
    events = [item async for item in service.stream_chat("口头合同有效吗？", thread_id="t4")]
    assert next(item for item in events if item.event == "done").data["finish_reason"] == "error"
    main = next(item for item in events if item.event == "usage").data["main_llm"]
    assert (main["requests"], main["estimated"], main["model"]) == (1, True, "claude-sonnet-4-5")
    assert main["input_tokens"] > 0
    assert main["output_tokens"] == estimate_tokens("合同可以")
    [booked] = usage_repo.records
    assert booked[1] == "error"
    assert booked[0].main_llm.total_tokens == main["total_tokens"]


class FakeBrowserService:
    """Stands in for BrowserService, calling back from another thread as its
    browser worker does."""

    def __init__(self, result: BrowseResult) -> None:
        self.result = result
        self.calls: list[dict[str, Any]] = []

    async def run_task(
        self,
        task: str,
        start_url: str | None = None,
        site: str | None = None,
        on_event: Any = None,
    ) -> BrowseResult:
        self.calls.append(
            {"task": task, "start_url": start_url, "site": site, "on_event": on_event}
        )

        def worker() -> None:
            on_event(
                {
                    "type": "log",
                    "level": "INFO",
                    "t": 0.2,
                    "step": 1,
                    "message": "step 1: page.goto('https://flk.npc.gov.cn/')",
                }
            )
            on_event({"type": "step", "step": 1, "ok": True, "code": "page.goto(...)", "result": "ok"})
            on_event(
                {
                    "type": "done",
                    "status": "completed",
                    "steps": 1,
                    "trace_file": "browse_traces/browse_x.json",
                }
            )

        await asyncio.to_thread(worker)
        return self.result


async def test_chat_stream_relays_the_browser_sub_agent_trace_live() -> None:
    browser = FakeBrowserService(
        BrowseResult(
            status="completed",
            text="浏览结果：《劳动合同法》第四十六条",
            usage={"input": 10, "output": 2, "cache_read": 0, "cache_write": 0, "requests": 1},
            duration_ms=1200,
            trace={"status": "completed", "steps": 1, "trace_file": "browse_traces/browse_x.json"},
        )
    )
    settings = Settings(
        _env_file=None, agent_max_iterations=12, browser_context_window=64000
    )
    service, usage_repo, _ = _build_service(
        [
            {
                "type": "tool",
                "name": "browse",
                "args": {"task": "打开站点搜索劳动合同法", "start_url": "https://flk.npc.gov.cn/"},
                "id": "call_1",
                "usage_stream": GATEWAY_USAGE,
            },
            {"type": "final", "content": "第四十六条[S-…]。", "usage_stream": GATEWAY_USAGE},
        ],
        [build_browse_tool(browser, settings)],  # type: ignore[arg-type]
    )

    events = [item async for item in service.stream_chat("经济补偿的条件是什么？", thread_id="t5")]
    names = [item.event for item in events]
    start, end = names.index("tool_start"), names.index("tool_end")
    trace = [item for item in events if item.event == "browser_trace"]

    # Each sub-agent step reaches the client while the browse call is still open.
    assert len(trace) == 3
    assert start < names.index("browser_trace") < end
    run_id = events[start].data["run_id"]
    assert {item.data["run_id"] for item in trace} == {run_id}
    assert events[end].data["run_id"] == run_id
    assert [item.data["seq"] for item in trace] == [1, 2, 3]
    assert [item.data["type"] for item in trace] == ["log", "step", "done"]
    assert trace[0].data["step"] == 1 and trace[0].data["message"].startswith("step 1:")
    assert trace[-1].data["trace_file"] == "browse_traces/browse_x.json"

    tool_end = events[end].data
    assert (tool_end["name"], tool_end["success"]) == ("browse", True)
    # The sub-agent's spend is booked under the browse call as before.
    assert tool_end["usage"]["component"] == "browser_llm"
    assert tool_end["usage"]["input_tokens"] == 10
    assert usage_repo.records[0][0].browser_llm.requests == 1

    call = browser.calls[0]
    assert (call["start_url"], call["site"]) == ("https://flk.npc.gov.cn/", None)
    assert callable(call["on_event"])
