from __future__ import annotations

from typing import Any, Self

import httpx
import pytest
from fastapi import FastAPI
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.api.router import usage as usage_router
from app.repository.usage_repository import UsageRepository
from app.schema.usage import TokenUsage, TurnUsage, UsageTracker, usage_from_message
from app.service.chat_service import _tool_usage
from app.util import tokens as tokens_util
from app.util.tokens import estimate_tokens, estimate_tokens_batch, tokenizer_name


def _track(*reports: dict[str, Any]) -> TokenUsage:
    tracker = UsageTracker(model="default-model")
    for report in reports:
        tracker.observe(TokenUsage.from_anthropic_usage(report))
    result = tracker.result()
    assert result is not None
    return result


def test_stream_usage_takes_the_latest_reported_prompt_size() -> None:
    # A compatible gateway opens with a prompt pre-count and reports the billed
    # size last; summing the blocks would count the prompt twice.
    usage = _track(
        {"input_tokens": 93, "output_tokens": 0},
        {"input_tokens": 40, "output_tokens": 64, "total_tokens": 104},
    )
    assert (usage.input_tokens, usage.output_tokens, usage.total_tokens) == (40, 64, 104)
    assert (usage.requests, usage.model, usage.estimated) == (1, "default-model", False)


def test_stream_usage_keeps_what_the_final_block_omits() -> None:
    # The official API repeats neither the prompt nor the cache in message_delta.
    usage = _track(
        {
            "input_tokens": 7010,
            "output_tokens": 1,
            "input_token_details": {"cache_read": 5000, "cache_creation": 2000},
        },
        {"input_tokens": 0, "output_tokens": 293, "total_tokens": 293},
    )
    assert (usage.input_tokens, usage.cache_read_tokens, usage.cache_creation_tokens) == (7010, 5000, 2000)
    assert usage.output_tokens == 293


def test_stream_usage_ignores_blocks_without_counts() -> None:
    tracker = UsageTracker()
    tracker.observe(TokenUsage(model="m"))
    tracker.observe(TokenUsage.from_anthropic_usage({"input_tokens": 0, "output_tokens": 0}))
    assert tracker.result() is None
    assert TokenUsage.from_anthropic_usage(None).reported is False


def test_stream_usage_takes_the_model_from_a_count_less_chunk() -> None:
    # langchain-anthropic names the model on message_start, which carries no counts.
    tracker = UsageTracker(model="configured-model")
    tracker.observe(TokenUsage(model="reported-model"))
    tracker.observe(TokenUsage(input_tokens=40, output_tokens=12))
    result = tracker.result()
    assert result is not None
    assert result.model == "reported-model"


def test_browser_usage_counts_cached_tokens_inside_input() -> None:
    usage = TokenUsage.from_browser_usage(
        {"input": 100, "output": 20, "cache_read": 30, "cache_write": 5, "requests": 2},
        model="browser-model",
        cost_usd=0.0123,
        duration_ms=1500,
    )
    assert (usage.input_tokens, usage.cache_read_tokens, usage.cache_creation_tokens) == (135, 30, 5)
    assert (usage.output_tokens, usage.total_tokens, usage.requests) == (20, 155, 2)
    assert (usage.cost_usd, usage.duration_ms, usage.model) == (0.0123, 1500, "browser-model")
    assert TokenUsage.from_browser_usage({}).requests == 0


def test_turn_usage_sums_components_and_marks_the_estimate() -> None:
    turn = TurnUsage.empty(
        "t1", "turn1", browser_model="browser", embedding_model="embed"
    )
    turn.add_component(
        "main_llm",
        TokenUsage(input_tokens=40, output_tokens=10, total_tokens=50, requests=1, model="main"),
    )
    turn.add_component("embedding", TokenUsage.from_embedding_estimate(7))
    total = turn.total()
    assert (total.total_tokens, total.requests, total.model) == (57, 2, None)
    assert total.estimated is True

    data = turn.to_dict()
    assert (data["thread_id"], data["turn_id"], data["embedding_estimated"]) == ("t1", "turn1", True)
    assert data["embedding"]["model"] == "embed"
    assert data["browser_llm"]["model"] == "browser"
    assert data["main_llm"]["estimated"] is False
    assert TokenUsage.from_dict(data["main_llm"]) == turn.main_llm


def test_usage_from_message_reads_the_model_and_unwraps_generations() -> None:
    message = AIMessage(
        content="ok",
        usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        response_metadata={"model_name": "reported-model"},
    )
    usage = usage_from_message(message, default_model="configured-model")
    assert (usage.input_tokens, usage.output_tokens, usage.requests) == (10, 5, 1)
    assert usage.model == "reported-model"
    wrapped = usage_from_message(
        ChatResult(generations=[ChatGeneration(message=message)]),
        default_model="configured-model",
    )
    assert wrapped == usage
    bare = usage_from_message(AIMessage(content="ok"), default_model="configured-model")
    assert (bare.reported, bare.model, bare.requests) == (False, "configured-model", 0)


def test_tool_usage_comes_from_artifacts_or_the_retrieval_query() -> None:
    browse = {
        "usage": {
            "input": 100,
            "output": 20,
            "cache_read": 30,
            "cache_write": 5,
            "requests": 2,
            "component": "browser_llm",
            "cost_usd": 0.5,
            "duration_ms": 900,
        }
    }
    component, usage = _tool_usage(
        "browse", {"task": "打开站点"}, browse, default_models={"browser_llm": "configured"}
    )
    assert component == "browser_llm"
    assert (usage.input_tokens, usage.requests, usage.cost_usd, usage.duration_ms) == (135, 2, 0.5, 900)
    # The artifact names no model, so the configured one is filled in.
    assert usage.model == "configured"

    component, usage = _tool_usage(
        "ingest_material",
        {},
        {"usage": {"component": "embedding", "input_tokens": 500, "total_tokens": 500, "requests": 2}},
    )
    assert (component, usage.total_tokens, usage.requests) == ("embedding", 500, 2)

    component, usage = _tool_usage(
        "search_law_library", {"query": "合同形式"}, None, default_models={"embedding": "embed"}
    )
    assert component == "embedding"
    assert (usage.input_tokens, usage.requests, usage.estimated, usage.model) == (
        estimate_tokens("合同形式"),
        1,
        True,
        "embed",
    )

    assert _tool_usage("search_law_library", {"query": ""}, None) is None
    assert _tool_usage("ask_user", {"question": "?"}, {"sources": []}) is None
    assert _tool_usage("search_law_library", "not-a-dict", None) is None
    assert _tool_usage("ingest_material", {}, {"usage": {"component": "other"}}) is None


def test_estimate_tokens_handles_empty_and_mixed_text() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens(None) == 0
    assert estimate_tokens("合同形式") > 0
    assert estimate_tokens("a" * 400) > estimate_tokens("a" * 100)
    assert estimate_tokens_batch(["合同", "contract", ""]) == (
        estimate_tokens("合同") + estimate_tokens("contract")
    )


def test_estimate_tokens_falls_back_to_length_without_the_table(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tokens_util, "_load_encoding", lambda: None)
    assert estimate_tokens("abcdef") == 4
    assert estimate_tokens("合") == 1
    assert tokenizer_name() == "chars/1.5"


async def test_preload_encoding_reports_without_raising() -> None:
    assert isinstance(await tokens_util.preload_encoding(timeout=0.001), bool)
    assert tokenizer_name() in {"tiktoken/cl100k_base", "chars/1.5"}


class _FakeCursor:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def executemany(self, query: str, rows: list[tuple[Any, ...]]) -> None:
        self._rows.extend(rows)

    async def fetchall(self) -> list[Any]:
        return self._rows

    async def fetchone(self) -> Any | None:
        return self._rows[0] if self._rows else None


class _FakeConnection:
    def __init__(self, rows: list[Any], results: list[list[Any]]) -> None:
        self._cursor = _FakeCursor(rows)
        self._results = list(results)
        self.queries: list[tuple[str, Any]] = []

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    def transaction(self) -> _FakeConnection:
        return self

    def cursor(self) -> _FakeCursor:
        return self._cursor

    async def execute(self, query: str, params: Any = None) -> _FakeCursor:
        self.queries.append((query, params))
        if "UPDATE usage_events" in query and params:
            message_id, thread_id, turn_id = params
            rows = self._cursor._rows
            for index, row in enumerate(rows):
                if (
                    isinstance(row, tuple)
                    and len(row) > 2
                    and row[0] == thread_id
                    and row[1] == turn_id
                    and row[2] is None
                ):
                    updated = list(row)
                    updated[2] = message_id
                    rows[index] = tuple(updated)
        return _FakeCursor(self._results.pop(0) if self._results else [])


class _FakePool:
    def __init__(self) -> None:
        self.rows: list[Any] = []
        self.results: list[list[Any]] = []
        self.connections: list[_FakeConnection] = []

    def connection(self) -> _FakeConnection:
        conn = _FakeConnection(self.rows, self.results)
        self.connections.append(conn)
        return conn


async def test_record_turn_writes_one_row_per_consumed_component() -> None:
    pool = _FakePool()
    repo = UsageRepository(pool)  # type: ignore[arg-type]
    turn = TurnUsage.empty("t1", "turn1", embedding_model="embed")
    turn.add_component(
        "main_llm", TokenUsage(input_tokens=40, output_tokens=10, total_tokens=50, requests=1)
    )
    turn.add_component("embedding", TokenUsage.from_embedding_estimate(7))

    assert await repo.record_turn(turn, phase="interrupted") == 2
    rows = pool.rows
    assert [(row[0], row[1], row[2], row[3], row[9]) for row in rows] == [
        ("t1", "turn1", None, "main_llm", 50),
        ("t1", "turn1", None, "embedding", 7),
    ]
    assert [row[13] for row in rows] == [False, True]
    assert [row[14].obj for row in rows] == [{"phase": "interrupted"}] * 2

    # The resumed turn finishes with an answer: the earlier rows are linked to it.
    assert await repo.record_turn(
        TurnUsage.empty("t1", "turn1"), phase="completed", message_id="msg-1"
    ) == 0
    assert [row[2] for row in rows] == ["msg-1", "msg-1"]
    assert await repo.record_turn(TurnUsage.empty("t1", "turn2"), phase="completed") == 0


async def test_get_message_usage_groups_by_message_and_component() -> None:
    def row(message_id: str, turn_id: str, component: str, **values: Any) -> dict[str, Any]:
        return {
            "message_id": message_id,
            "turn_id": turn_id,
            "component": component,
            "model": values.pop("model", "model"),
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_tokens": 0,
            "cache_creation_tokens": 0,
            "total_tokens": 0,
            "requests": 1,
            "cost_usd": None,
            "estimated": False,
            **values,
        }

    pool = _FakePool()
    pool.results = [
        [
            row("m1", "turn1", "main_llm", input_tokens=100, output_tokens=20, total_tokens=120, requests=2),
            row("m1", "turn1", "embedding", input_tokens=7, total_tokens=7, estimated=True),
            row("m2", "turn2", "main_llm", input_tokens=10, total_tokens=10),
        ]
    ]
    repo = UsageRepository(pool)  # type: ignore[arg-type]
    usage = await repo.get_message_usage("t1")

    assert set(usage) == {"m1", "m2"}
    assert usage["m1"]["turn_id"] == "turn1"
    assert usage["m1"]["main_llm"]["total_tokens"] == 120
    assert usage["m1"]["main_llm"]["requests"] == 2
    assert usage["m1"]["embedding"]["total_tokens"] == 7
    assert usage["m1"]["embedding_estimated"] is True
    assert usage["m1"]["total"]["total_tokens"] == 127
    assert usage["m2"]["total"]["total_tokens"] == 10
    assert pool.connections[0].queries[0][1] == ("t1",)


class _FakeUsageRepo:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def get_summary(self, thread_id: str | None = None, days: int | None = None) -> dict:
        self.calls.append(("summary", {"thread_id": thread_id, "days": days}))
        return {"events": 3, "total": {"total_tokens": 120}}

    async def get_thread_usage(self, thread_id: str, limit: int = 50) -> dict:
        self.calls.append(("thread", {"thread_id": thread_id, "limit": limit}))
        return {"events": 3 if thread_id == "t1" else 0, "turns": []}


async def test_usage_routes() -> None:
    app = FastAPI()
    app.include_router(usage_router.router)
    repo = _FakeUsageRepo()
    app.state.usage_repo = repo
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        summary = await client.get("/usage/summary", params={"days": 7})
        assert summary.status_code == 200
        assert summary.json()["total"]["total_tokens"] == 120
        assert repo.calls[-1] == ("summary", {"thread_id": None, "days": 7})

        thread = await client.get("/usage/threads/t1", params={"limit": 5})
        assert thread.status_code == 200
        assert repo.calls[-1] == ("thread", {"thread_id": "t1", "limit": 5})

        missing = await client.get("/usage/threads/never-chatted")
        assert missing.status_code == 404
        assert (await client.get("/usage/summary", params={"days": 0})).status_code == 422
        assert (await client.get("/usage/threads/bad%20id")).status_code == 422
