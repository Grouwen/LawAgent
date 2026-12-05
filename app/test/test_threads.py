from __future__ import annotations

from typing import Any, Self

import httpx
from fastapi import FastAPI
from langgraph.checkpoint.base.id import uuid6

from app.api.router import chat as chat_router
from app.repository.thread_repository import ThreadRepository, checkpoint_datetime
from app.schema.chat import ThreadListResponse, ThreadSummary
from app.util.time import utc_now


def test_checkpoint_datetime_reads_the_uuid6_timestamp() -> None:
    now = utc_now()
    parsed = checkpoint_datetime(str(uuid6(clock_seq=-2)))
    assert parsed is not None
    assert abs((now - parsed).total_seconds()) < 5

    assert checkpoint_datetime("not-a-uuid") is None
    assert checkpoint_datetime(None) is None
    # UUIDv4 carries no timestamp.
    assert checkpoint_datetime("3f6b0f8e-1b0c-4c67-9c1e-0a4f5a0f9b11") is None


class _Cursor:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    async def fetchall(self) -> list[dict[str, Any]]:
        return self._rows

    async def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None


class _Connection:
    def __init__(self, results: list[list[dict[str, Any]]]) -> None:
        self._results = list(results)
        self.queries: list[tuple[str, Any]] = []

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def execute(self, query: str, params: Any = None) -> _Cursor:
        self.queries.append((query, params))
        return _Cursor(self._results.pop(0))


class _Pool:
    def __init__(self, results: list[list[dict[str, Any]]]) -> None:
        self.results = results
        self.connections: list[_Connection] = []

    def connection(self) -> _Connection:
        conn = _Connection(self.results)
        self.connections.append(conn)
        return conn


async def test_list_threads_maps_rows_and_filters_by_user() -> None:
    pool = _Pool(
        [
            [
                {
                    "thread_id": "t1",
                    "user_id": "u1",
                    "title": "口头合同有效吗？",
                    "preview": "合同可以采用书面形式。",
                    "turns": 2,
                    "pending": False,
                    "created_at": utc_now(),
                    "updated_at": utc_now(),
                }
            ],
            [{"total": 7}],
        ]
    )
    repo = ThreadRepository(pool)  # type: ignore[arg-type]
    rows, total = await repo.list_threads(limit=10, offset=5, user_id="u1")

    assert total == 7
    assert rows[0]["thread_id"] == "t1"
    list_query, list_params = pool.connections[0].queries[0]
    assert "FROM chat_threads" in list_query
    assert list_params == ("u1", "u1", 10, 5)
    count_query, count_params = pool.connections[0].queries[1]
    assert "count(*)" in count_query
    assert count_params == ("u1", "u1")


async def test_list_threads_clamps_paging_and_skips_the_user_filter() -> None:
    pool = _Pool([[], [{"total": 0}]])
    repo = ThreadRepository(pool)  # type: ignore[arg-type]
    await repo.list_threads(limit=10_000, offset=-3)
    assert pool.connections[0].queries[0][1] == (None, None, 200, 0)


class _FakeChatService:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def list_threads(
        self, limit: int = 50, offset: int = 0, user_id: str | None = None
    ) -> ThreadListResponse:
        self.calls.append({"limit": limit, "offset": offset, "user_id": user_id})
        return ThreadListResponse(
            threads=[
                ThreadSummary(
                    thread_id="t1",
                    title="口头合同有效吗？",
                    turns=1,
                    updated_at="2026-12-05T12:00:00+08:00",
                )
            ],
            total=1,
            limit=limit,
            offset=offset,
        )


async def test_thread_list_route() -> None:
    app = FastAPI()
    app.include_router(chat_router.router)
    service = _FakeChatService()
    app.state.chat_service = service

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/chat/threads", params={"limit": 20, "offset": 3, "user_id": "u1"})
        assert response.status_code == 200
        body = response.json()
        assert body["total"] == 1
        assert body["threads"][0]["thread_id"] == "t1"
        assert service.calls[-1] == {"limit": 20, "offset": 3, "user_id": "u1"}

        assert (await client.get("/chat/threads", params={"limit": 0})).status_code == 422
        assert (await client.get("/chat/threads", params={"offset": -1})).status_code == 422