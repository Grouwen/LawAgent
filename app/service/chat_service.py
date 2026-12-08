from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    ToolMessage,
)
from langgraph.errors import GraphInterrupt
from langgraph.types import Command, Interrupt

from app.agent.core.citations import CitationStream, SourceRegistry
from app.config.settings import Settings
from app.schema.chat import (
    ThreadListResponse,
    ThreadMessage,
    ThreadStateResponse,
    ThreadSummary,
)
from app.schema.sse import SSEEvent, event
from app.schema.usage import TokenUsage, TurnUsage, UsageTracker, usage_from_message
from app.service.browse_trace import TRACE_EVENT
from app.util.images import find_image_ids, strip_image_markers
from app.util.text import truncate
from app.util.time import format_datetime
from app.util.tokens import estimate_tokens

logger = logging.getLogger(__name__)

_RETRIEVAL_TOOLS = {
    "search_law_library",
    "search_case_library",
    "search_judgment_library",
}

# Nodes whose model calls stream to the client and count toward token usage.
# `limit` makes one final, tool-free summarization call at the iteration cap.
_MODEL_NODES = {"agent", "limit"}

_CITATION_MARKER_RE = re.compile(
    r"\s*(?:\[|【)\s*(?:[Ss]-[0-9a-fA-F]{6,12}|\d{1,3})\s*(?:\]|】)"
)
_WHITESPACE_RE = re.compile(r"\s+")


def _thread_title(text: str) -> str:
    """The user's first message, one line, as a conversation title."""
    cleaned = strip_image_markers(text)
    return truncate(_WHITESPACE_RE.sub(" ", cleaned).strip(), 60, suffix="…") or "图片咨询"


def _thread_preview(text: str) -> str:
    """The answer as a list preview: citation markers dropped, one line."""
    cleaned = strip_image_markers(_CITATION_MARKER_RE.sub("", text))
    return truncate(_WHITESPACE_RE.sub(" ", cleaned).strip(), 160, suffix="…")


def content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") in {
                "text",
                "input_text",
                "output_text",
            }:
                parts.append(str(block.get("text") or ""))
        return "".join(parts)
    return str(content)


def thinking_text(content: Any, additional_kwargs: Any = None) -> str:
    """The model's reasoning deltas, kept separate from the visible answer.

    Anthropic-style streams carry `{"type": "thinking", "thinking": "..."}`
    blocks; some OpenAI-compatible gateways put the text in
    `additional_kwargs["reasoning_content"]` instead. Redacted thinking is not
    exposed.
    """
    parts: list[str] = []
    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict) or block.get("type") not in {
                "thinking",
                "reasoning",
            }:
                continue
            value = block.get("thinking") or block.get("reasoning") or block.get("text")
            if isinstance(value, str) and value:
                parts.append(value)
    if not parts and isinstance(additional_kwargs, dict):
        value = additional_kwargs.get("reasoning_content")
        if isinstance(value, str) and value:
            parts.append(value)
    return "".join(parts)


def _message_text(message: Any) -> str:
    return content_text(getattr(message, "content", ""))


def _preview(value: Any, limit: int = 800) -> str:
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = str(value)
    return truncate(text, limit, suffix="…")


def _error_text(error: BaseException) -> str:
    return truncate(f"{type(error).__name__}: {error}", 1000, suffix="…")


def _unwrap_tool_output(output: Any) -> tuple[Any, Any, str | None]:
    if isinstance(output, ToolMessage):
        return output.content, output.artifact, output.tool_call_id
    if isinstance(output, tuple) and len(output) == 2:
        return output[0], output[1], None
    return output, None, None


def _artifact_count(artifact: Any) -> int:
    if isinstance(artifact, list):
        return len(artifact)
    if isinstance(artifact, dict):
        sources = artifact.get("sources")
        return len(sources) if isinstance(sources, list) else 0
    return 0


def _tool_usage(
    name: str,
    tool_input: Any,
    artifact: Any,
    default_models: dict[str, str | None] | None = None,
) -> tuple[str, TokenUsage] | None:
    """What a finished tool call consumed.

    ingest/browse report it in their artifact. Retrieval tools embed exactly one
    query and the embeddings API exposes no usage, so that query is estimated.
    """

    def finish(component: str, usage: TokenUsage) -> tuple[str, TokenUsage]:
        usage.model = usage.model or (default_models or {}).get(component)
        return component, usage

    reported = artifact.get("usage") if isinstance(artifact, dict) else None
    if isinstance(reported, dict):
        component = str(reported.get("component") or "")
        if component == "browser_llm":
            return finish(
                component,
                TokenUsage.from_browser_usage(
                    reported,
                    cost_usd=reported.get("cost_usd"),
                    duration_ms=reported.get("duration_ms"),
                ),
            )
        if component == "embedding":
            return finish(component, TokenUsage.from_dict(reported))
    if name in _RETRIEVAL_TOOLS and isinstance(tool_input, dict):
        tokens = estimate_tokens(str(tool_input.get("query") or ""))
        if tokens:
            return finish("embedding", TokenUsage.from_embedding_estimate(tokens))
    return None


def _estimate_message_tokens(message: Any) -> int:
    tokens = estimate_tokens(_message_text(message))
    for call in getattr(message, "tool_calls", None) or []:
        if isinstance(call, dict):
            tokens += estimate_tokens(str(call.get("name") or "")) + estimate_tokens(
                json.dumps(call.get("args"), ensure_ascii=False, default=str)
            )
    return tokens


@dataclass
class _Segment:
    index: int
    stream: CitationStream
    raw_text: str = ""
    text: str = ""
    closed: bool = False
    started: bool = False


@dataclass
class _RunState:
    registry: SourceRegistry = field(default_factory=SourceRegistry)
    segments: list[_Segment] = field(default_factory=list)
    current: _Segment | None = None
    tool_starts: dict[str, dict[str, Any]] = field(default_factory=dict)
    llm: UsageTracker | None = None
    llm_started: float | None = None
    llm_input: Any = None
    llm_chunks: int = 0


class ChatService:
    def __init__(
        self,
        graph: Any,
        settings: Settings,
        checkpointer: Any,
        usage_repo: Any,
        thread_repo: Any,
    ) -> None:
        self.graph = graph
        self.settings = settings
        self.checkpointer = checkpointer
        self.usage_repo = usage_repo
        self.thread_repo = thread_repo
        self._active_threads: set[str] = set()
        self._active_lock = asyncio.Lock()
        self._thread_sources: dict[str, SourceRegistry] = {}
        self._registry_lock = asyncio.Lock()

    def _config(self, thread_id: str) -> dict[str, Any]:
        return {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": self.settings.recursion_limit,
        }

    async def _acquire(self, thread_id: str) -> bool:
        async with self._active_lock:
            if thread_id in self._active_threads:
                return False
            self._active_threads.add(thread_id)
            return True

    async def _release(self, thread_id: str) -> None:
        async with self._active_lock:
            self._active_threads.discard(thread_id)

    async def _reset_registry(self, thread_id: str) -> SourceRegistry:
        registry = SourceRegistry()
        async with self._registry_lock:
            self._thread_sources[thread_id] = registry
            self._prune_registries(thread_id)
        return registry

    async def _get_registry(self, thread_id: str) -> SourceRegistry:
        async with self._registry_lock:
            registry = self._thread_sources.get(thread_id)
            if registry is None:
                registry = SourceRegistry()
                self._thread_sources[thread_id] = registry
                self._prune_registries(thread_id)
            return registry

    def _prune_registries(self, current_thread: str, max_threads: int = 200) -> None:
        while len(self._thread_sources) > max_threads:
            oldest = next(iter(self._thread_sources))
            if oldest == current_thread:
                break
            self._thread_sources.pop(oldest, None)

    @staticmethod
    def _restore_sources(messages: list[AnyMessage], registry: SourceRegistry) -> int:
        restored = 0
        for message in messages:
            if isinstance(message, ToolMessage):
                restored += registry.add_artifact(message.artifact)
        return restored

    @staticmethod
    def _pending_interrupts(state: Any) -> list[Interrupt]:
        return [
            item
            for task in (getattr(state, "tasks", ()) or ())
            for item in (getattr(task, "interrupts", ()) or ())
        ]

    @staticmethod
    def _interrupt_payload(item: Interrupt, thread_id: str) -> dict[str, Any]:
        value = item.value if isinstance(item.value, dict) else {"question": str(item.value)}
        return {
            "interrupt_id": item.id,
            "thread_id": thread_id,
            **value,
        }

    async def _catalogue_start(self, thread_id: str, user_id: str, message: str) -> None:
        """List metadata is auxiliary: a failure here must not stop the chat."""
        try:
            await self.thread_repo.start_turn(thread_id, user_id, _thread_title(message))
        except Exception:
            logger.exception("更新会话列表失败（开始）：thread=%s", thread_id)

    async def _catalogue_finish(
        self,
        thread_id: str,
        final_text: str | None,
        interrupted: bool,
    ) -> None:
        try:
            await self.thread_repo.finish_turn(
                thread_id,
                preview=_thread_preview(final_text) if final_text else None,
                pending=interrupted,
            )
        except Exception:
            logger.exception("更新会话列表失败（结束）：thread=%s", thread_id)

    async def list_threads(
        self,
        limit: int = 50,
        offset: int = 0,
        user_id: str | None = None,
    ) -> ThreadListResponse:
        """Conversation list, newest first.

        Threads that predate the catalogue are adopted from their checkpoints;
        their title and preview are derived from the state the first time they
        are listed.
        """
        try:
            await self.thread_repo.sync_from_checkpoints()
        except Exception:
            logger.exception("从 checkpoint 采纳历史会话失败")
        rows, total = await self.thread_repo.list_threads(
            limit=limit, offset=offset, user_id=user_id
        )

        summaries: list[ThreadSummary] = []
        for row in rows:
            if row.get("title") is None:
                details = await self._derive_thread_details(str(row["thread_id"]))
                if details is not None:
                    try:
                        await self.thread_repo.update_details(str(row["thread_id"]), **details)
                    except Exception:
                        logger.exception("补齐会话信息失败：thread=%s", row["thread_id"])
                    row = {**row, **details}
            summaries.append(
                ThreadSummary(
                    thread_id=str(row["thread_id"]),
                    user_id=row.get("user_id"),
                    title=row.get("title"),
                    preview=row.get("preview"),
                    turns=int(row.get("turns") or 0),
                    pending=bool(row.get("pending")),
                    created_at=format_datetime(row.get("created_at")),
                    updated_at=format_datetime(row.get("updated_at")),
                )
            )
        return ThreadListResponse(
            threads=summaries,
            total=total,
            limit=limit,
            offset=offset,
        )

    async def _derive_thread_details(self, thread_id: str) -> dict[str, Any] | None:
        try:
            state = await self.graph.aget_state(self._config(thread_id))
        except Exception:
            logger.exception("读取会话状态失败：thread=%s", thread_id)
            return None
        messages = list((state.values or {}).get("messages") or [])
        humans = [message for message in messages if isinstance(message, HumanMessage)]
        _, final_raw = self._select_final_message(messages)
        return {
            "title": _thread_title(_message_text(humans[0])) if humans else "新会话",
            "preview": _thread_preview(final_raw) if final_raw else None,
            "turns": len(humans),
            "pending": bool(self._pending_interrupts(state)),
        }

    async def stream_chat(
        self,
        message: str,
        thread_id: str | None = None,
        user_id: str = "default",
        images: list[str] | None = None,
    ) -> AsyncIterator[SSEEvent]:
        thread_id = thread_id or uuid.uuid4().hex
        config = self._config(thread_id)
        if not await self._acquire(thread_id):
            yield event("error", thread_id=thread_id, message="该会话正在处理中，请等待当前回答结束")
            yield event("done", thread_id=thread_id, interrupted=False, finish_reason="error")
            return

        try:
            state = await self.graph.aget_state(config)
            pending = self._pending_interrupts(state)
            if pending:
                yield event(
                    "error",
                    thread_id=thread_id,
                    message="该会话正在等待你回答问题，请调用 /api/v1/chat/resume 继续",
                    interrupt_ids=[item.id for item in pending],
                )
                yield event("done", thread_id=thread_id, interrupted=True, finish_reason="error")
                return

            turn_id = uuid.uuid4().hex
            yield event("thread", thread_id=thread_id, turn_id=turn_id)
            logger.info(
                "开始对话：thread=%s turn=%s chars=%s images=%s",
                thread_id,
                turn_id,
                len(message),
                len(images or []),
            )
            registry = await self._reset_registry(thread_id)
            await self._catalogue_start(thread_id, user_id, message)
            # The checkpointed message stays text-only: uploaded image ids are
            # recorded as [图片: id] markers, and the agent node re-expands the
            # current turn's markers into inline multimodal content at model
            # call time (see graph/nodes/agent.py).
            user_text = message
            image_ids = find_image_ids(message)
            for image_id in images or []:
                if image_id not in image_ids:
                    user_text += f"\n[图片: {image_id}]"
            input_state = {
                "messages": [HumanMessage(content=user_text)],
                "iterations": 0,
                "user_id": user_id,
                "turn_id": turn_id,
            }
            final_text: str | None = None
            interrupted = False
            try:
                async for item in self._run_graph(
                    input_state, config, thread_id, registry, turn_id
                ):
                    if item.event == "final":
                        final_text = str(item.data.get("content") or "")
                    elif item.event == "done":
                        interrupted = bool(item.data.get("interrupted"))
                    yield item
            finally:
                await self._catalogue_finish(thread_id, final_text, interrupted)
        finally:
            await self._release(thread_id)

    async def stream_resume(
        self,
        thread_id: str,
        answer: str | list[str],
        interrupt_id: str | None = None,
    ) -> AsyncIterator[SSEEvent]:
        config = self._config(thread_id)
        if not await self._acquire(thread_id):
            yield event("error", thread_id=thread_id, message="该会话正在处理中，请稍后再试")
            yield event("done", thread_id=thread_id, interrupted=False, finish_reason="error")
            return

        try:
            state = await self.graph.aget_state(config)
            pending = self._pending_interrupts(state)
            if not pending:
                yield event("error", thread_id=thread_id, message="该会话没有待回答的问题")
                yield event("done", thread_id=thread_id, interrupted=False, finish_reason="error")
                return

            if interrupt_id:
                matched = [item for item in pending if item.id == interrupt_id]
                if not matched:
                    yield event(
                        "error",
                        thread_id=thread_id,
                        message="interrupt_id 不匹配，可能已回答或已过期",
                        interrupt_ids=[item.id for item in pending],
                    )
                    yield event("done", thread_id=thread_id, interrupted=True, finish_reason="error")
                    return
                resume_value: Any = (
                    {interrupt_id: answer} if len(pending) > 1 else answer
                )
            else:
                if len(pending) > 1:
                    yield event(
                        "error",
                        thread_id=thread_id,
                        message="存在多个待回答项，请提供 interrupt_id",
                        interrupt_ids=[item.id for item in pending],
                    )
                    yield event("done", thread_id=thread_id, interrupted=True, finish_reason="error")
                    return
                resume_value = answer

            # The resumed run is the rest of the same user turn: threads started
            # before usage tracking have no turn_id and get a fresh one.
            values = state.values or {}
            turn_id = str(values.get("turn_id") or "") or uuid.uuid4().hex
            yield event("thread", thread_id=thread_id, turn_id=turn_id)
            logger.info("恢复对话：thread=%s turn=%s interrupt=%s", thread_id, turn_id, interrupt_id or "auto")
            registry = await self._get_registry(thread_id)
            messages = list(values.get("messages") or [])
            restored = self._restore_sources(messages, registry)
            if restored:
                logger.info("从 checkpoint 恢复 %s 个来源", restored)
            final_text: str | None = None
            interrupted = False
            try:
                async for item in self._run_graph(
                    Command(resume=resume_value), config, thread_id, registry, turn_id
                ):
                    if item.event == "final":
                        final_text = str(item.data.get("content") or "")
                    elif item.event == "done":
                        interrupted = bool(item.data.get("interrupted"))
                    yield item
            finally:
                await self._catalogue_finish(thread_id, final_text, interrupted)
        finally:
            await self._release(thread_id)

    def _start_segment(self, run: _RunState) -> _Segment:
        segment = _Segment(index=len(run.segments), stream=CitationStream(run.registry))
        run.segments.append(segment)
        run.current = segment
        return segment

    def _estimate_prompt_tokens(self, input_messages: Any) -> int:
        groups = (
            input_messages.get("messages")
            if isinstance(input_messages, dict)
            else input_messages
        )
        prompt = 0
        for group in groups or []:
            for message in group if isinstance(group, (list, tuple)) else [group]:
                prompt += _estimate_message_tokens(message)
        return prompt

    def _estimate_llm_usage(self, input_messages: Any, output: Any) -> TokenUsage:
        """Counted locally and labeled estimated. `output` is the final message, or
        the text streamed so far when the request was cut short."""
        prompt = self._estimate_prompt_tokens(input_messages)
        if isinstance(output, str):
            completion = estimate_tokens(output)
        else:
            completion = _estimate_message_tokens(output) if output is not None else 0
        return TokenUsage(
            input_tokens=prompt,
            output_tokens=completion,
            total_tokens=prompt + completion,
            requests=1,
            model=self.settings.llm_model,
            estimated=True,
        )

    def _settle_llm_call(
        self,
        run: _RunState,
        turn_usage: TurnUsage,
        output: Any = None,
    ) -> None:
        """Book the in-flight main-LLM request.

        `output` is the final message when the request ended normally. Without it
        the request was cut short (cancelled, or failed mid-stream): a request
        that had started streaming is billed by the endpoint, so it is estimated.
        """
        tracker, run.llm = run.llm, None
        started, run.llm_started = run.llm_started, None
        llm_input, run.llm_input = run.llm_input, None
        streamed, run.llm_chunks = run.llm_chunks, 0
        if tracker is None:
            return
        usage = tracker.result()
        if output is None:
            if usage is None:
                if not streamed:
                    return
                partial = run.current.raw_text if run.current else ""
                usage = self._estimate_llm_usage(llm_input, partial)
        elif usage is None:
            # No counts on the stream: a non-streaming style model may still put
            # usage on the final message.
            usage = usage_from_message(output, default_model=self.settings.llm_model)
            if not usage.reported:
                usage = self._estimate_llm_usage(llm_input, output)
        if usage is not None and not usage.input_tokens:
            # Counts arrived but never a prompt size: count that part locally.
            usage.input_tokens = self._estimate_prompt_tokens(llm_input)
            usage.total_tokens = usage.input_tokens + usage.output_tokens
            usage.estimated = True
        if usage is None:
            return
        if started is not None:
            usage.duration_ms = int((time.perf_counter() - started) * 1000)
        turn_usage.main_llm.add(usage)

    async def _run_graph(
        self,
        input_value: Any,
        config: dict[str, Any],
        thread_id: str,
        registry: SourceRegistry,
        turn_id: str,
    ) -> AsyncIterator[SSEEvent]:
        run = _RunState(registry=registry)
        turn_usage = TurnUsage.empty(
            thread_id,
            turn_id,
            browser_model=self.settings.effective_browser_llm_model,
            embedding_model=self.settings.embedding_model,
        )
        tool_call_count = 0
        recorded = False

        async def record(phase: str, message_id: str | None = None) -> None:
            nonlocal recorded
            if recorded:
                return
            recorded = True
            # A request still in flight (cancelled or failed mid-stream) books
            # what it reported so far.
            self._settle_llm_call(run, turn_usage)
            try:
                await self.usage_repo.record_turn(
                    turn_usage, phase=phase, message_id=message_id
                )
            except Exception:  # accounting must not break the reply
                logger.exception("记录 token 用量失败：thread=%s turn=%s", thread_id, turn_id)

        try:
            async for raw_event in self.graph.astream_events(
                input_value, config=config, version="v2"
            ):
                kind = raw_event.get("event")
                metadata = raw_event.get("metadata") or {}
                node = metadata.get("langgraph_node")
                data = raw_event.get("data") or {}

                if kind == "on_chat_model_start" and node in _MODEL_NODES:
                    if run.current and not run.current.closed:
                        tail = run.current.stream.flush()
                        if tail:
                            if not run.current.started:
                                run.current.started = True
                                yield event("assistant_start", segment=run.current.index)
                            run.current.text += tail
                            yield event("token", content=tail, segment=run.current.index)
                        run.current.closed = True
                        if run.current.started:
                            yield event("assistant_end", segment=run.current.index)
                    self._start_segment(run)
                    run.llm = UsageTracker(model=self.settings.llm_model)
                    run.llm_started = time.perf_counter()
                    run.llm_input = data.get("input")

                elif kind == "on_chat_model_stream" and node in _MODEL_NODES:
                    chunk = data.get("chunk")
                    if run.llm is None:
                        run.llm = UsageTracker(model=self.settings.llm_model)
                    # No default here: the name the endpoint reports must win over
                    # the configured one, which only seeds the tracker.
                    run.llm.observe(usage_from_message(chunk))
                    run.llm_chunks += 1
                    thinking = thinking_text(
                        getattr(chunk, "content", None),
                        getattr(chunk, "additional_kwargs", None),
                    )
                    if thinking:
                        if run.current is None or run.current.closed:
                            self._start_segment(run)
                        # Streamed live only: thinking never enters the final
                        # answer, citations, history, or the checkpoint.
                        yield event("thinking", content=thinking, segment=run.current.index)
                    text = content_text(getattr(chunk, "content", None))
                    if not text:
                        continue
                    if run.current is None or run.current.closed:
                        self._start_segment(run)
                    if not run.current.started:
                        run.current.started = True
                        yield event("assistant_start", segment=run.current.index)
                    run.current.raw_text += text
                    rewritten = run.current.stream.feed(text)
                    if rewritten:
                        run.current.text += rewritten
                        yield event("token", content=rewritten, segment=run.current.index)

                elif kind == "on_chat_model_end" and node in _MODEL_NODES:
                    self._settle_llm_call(run, turn_usage, data.get("output"))
                    if run.current is None or run.current.closed:
                        self._start_segment(run)
                    output = data.get("output")
                    if not run.current.raw_text:
                        text = content_text(getattr(output, "content", None))
                        if text:
                            if not run.current.started:
                                run.current.started = True
                                yield event("assistant_start", segment=run.current.index)
                            run.current.raw_text += text
                            rewritten = run.current.stream.feed(text)
                            if rewritten:
                                run.current.text += rewritten
                                yield event("token", content=rewritten, segment=run.current.index)
                    tail = run.current.stream.flush()
                    if tail:
                        if not run.current.started:
                            run.current.started = True
                            yield event("assistant_start", segment=run.current.index)
                        run.current.text += tail
                        yield event("token", content=tail, segment=run.current.index)
                    run.current.closed = True
                    if run.current.started:
                        yield event("assistant_end", segment=run.current.index)
                    run.current = None

                elif kind == "on_custom_event" and raw_event.get("name") == TRACE_EVENT:
                    # What the browser sub-agent is doing, live. The event's
                    # run_id is the browse call's: the same one tool_start/tool_end carry.
                    yield event(
                        TRACE_EVENT,
                        run_id=str(raw_event.get("run_id")),
                        **(data or {}),
                    )

                elif kind == "on_tool_start":
                    run_id = str(raw_event.get("run_id"))
                    name = str(raw_event.get("name") or "unknown")
                    run.tool_starts[run_id] = {
                        "start": time.perf_counter(),
                        "name": name,
                        "input": data.get("input"),
                    }
                    tool_call_count += 1
                    yield event(
                        "tool_start",
                        run_id=run_id,
                        name=name,
                        input=_preview(data.get("input")),
                    )

                elif kind == "on_tool_end":
                    run_id = str(raw_event.get("run_id"))
                    started = run.tool_starts.pop(run_id, None)
                    duration_ms = (
                        int((time.perf_counter() - started["start"]) * 1000) if started else None
                    )
                    output = data.get("output")
                    content, artifact, tool_call_id = _unwrap_tool_output(output)
                    added = run.registry.add_artifact(artifact)
                    success = True
                    if isinstance(artifact, dict) and isinstance(artifact.get("success"), bool):
                        success = artifact["success"]
                    name = str(raw_event.get("name") or (started or {}).get("name") or "unknown")
                    booked = _tool_usage(
                        name,
                        (started or {}).get("input"),
                        artifact,
                        default_models={
                            "browser_llm": self.settings.effective_browser_llm_model,
                            "embedding": self.settings.embedding_model,
                        },
                    )
                    tool_usage: dict[str, Any] = {}
                    if booked is not None:
                        component, usage = booked
                        turn_usage.add_component(component, usage)
                        # Consumed tokens count whether or not the task succeeded.
                        tool_usage = {"usage": {"component": component, **usage.to_dict()}}
                    yield event(
                        "tool_end",
                        run_id=run_id,
                        name=name,
                        success=success,
                        output=_preview(content),
                        tool_call_id=tool_call_id,
                        duration_ms=duration_ms,
                        sources_added=added,
                        artifact_count=_artifact_count(artifact),
                        **tool_usage,
                    )

                elif kind == "on_tool_error":
                    error = data.get("error")
                    if isinstance(error, GraphInterrupt):
                        continue
                    run_id = str(raw_event.get("run_id"))
                    started = run.tool_starts.pop(run_id, None)
                    duration_ms = (
                        int((time.perf_counter() - started["start"]) * 1000) if started else None
                    )
                    yield event(
                        "tool_error",
                        run_id=run_id,
                        name=str(raw_event.get("name") or (started or {}).get("name") or "unknown"),
                        success=False,
                        error=_error_text(error) if isinstance(error, BaseException) else str(error),
                        tool_call_id=data.get("tool_call_id"),
                        duration_ms=duration_ms,
                    )

            state = await self.graph.aget_state(config)
            pending = self._pending_interrupts(state)
            if pending:
                for item in pending:
                    yield event(
                        "question",
                        **{**self._interrupt_payload(item, thread_id), "turn_id": turn_id},
                    )
                await record("interrupted")
                yield event("usage", **turn_usage.to_dict())
                yield event(
                    "done",
                    thread_id=thread_id,
                    turn_id=turn_id,
                    interrupted=True,
                    finish_reason="interrupted",
                    interrupt_ids=[item.id for item in pending],
                )
                return

            if run.current and not run.current.closed:
                tail = run.current.stream.flush()
                if tail:
                    if not run.current.started:
                        run.current.started = True
                        yield event("assistant_start", segment=run.current.index)
                    run.current.text += tail
                    yield event("token", content=tail, segment=run.current.index)
                run.current.closed = True
                if run.current.started:
                    yield event("assistant_end", segment=run.current.index)

            messages = list((state.values or {}).get("messages") or [])
            final_ai, final_raw = self._select_final_message(messages)

            usage_message_id: str | None = None
            if final_ai is not None and final_raw:
                already_streamed = bool(
                    run.segments
                    and final_raw.strip() == run.segments[-1].raw_text.strip()
                )
                if not already_streamed:
                    notice = CitationStream(run.registry)
                    notice_text = notice.feed(final_raw) + notice.flush()
                    if notice_text:
                        yield event(
                            "token",
                            content=notice_text,
                            segment=len(run.segments),
                        )

                final_stream = CitationStream(run.registry)
                final_text = final_stream.feed(final_raw) + final_stream.flush()
                citations = run.registry.citations_for(final_stream.used_ids)
                message_id = getattr(final_ai, "id", None) or uuid.uuid4().hex
                # Only the id stored on the checkpoint message can be matched by
                # the history endpoint; a synthesized one is event-only.
                usage_message_id = getattr(final_ai, "id", None)
            elif run.segments:
                last = run.segments[-1]
                final_stream = CitationStream(run.registry)
                final_text = final_stream.feed(last.raw_text) + final_stream.flush()
                citations = run.registry.citations_for(final_stream.used_ids)
                message_id = uuid.uuid4().hex
            else:
                final_text = "（本轮没有生成文本回答）"
                citations = []
                message_id = uuid.uuid4().hex

            await record("completed", usage_message_id)
            yield event("usage", **turn_usage.to_dict())
            yield event(
                "final",
                thread_id=thread_id,
                turn_id=turn_id,
                message_id=message_id,
                content=final_text,
            )
            yield event("citations", thread_id=thread_id, sources=citations)
            yield event(
                "done",
                thread_id=thread_id,
                turn_id=turn_id,
                interrupted=False,
                finish_reason="completed",
                tool_calls=tool_call_count,
            )

        except (asyncio.CancelledError, GeneratorExit):
            logger.info("SSE 客户端断开，取消会话：%s", thread_id)
            await record("cancelled")
            raise
        except Exception as exc:
            logger.exception("Agent 执行失败：thread=%s", thread_id)
            message = _error_text(exc)
            lowered = message.lower()
            if any(token in lowered for token in ("authentication", "permissiondenied", "401", "403")):
                message += "（请检查 .env 中的 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL）"
            await record("error")
            yield event("usage", **turn_usage.to_dict())
            yield event(
                "error",
                thread_id=thread_id,
                turn_id=turn_id,
                message=message,
                error_type=type(exc).__name__,
            )
            yield event(
                "done",
                thread_id=thread_id,
                turn_id=turn_id,
                interrupted=False,
                finish_reason="error",
            )

    @staticmethod
    def _select_final_message(messages: list[AnyMessage]) -> tuple[AIMessage | None, str]:
        for message in reversed(messages):
            if isinstance(message, AIMessage):
                text = _message_text(message).strip()
                if text and not getattr(message, "tool_calls", None):
                    return message, text
        for message in reversed(messages):
            if isinstance(message, AIMessage):
                text = _message_text(message).strip()
                if text:
                    return message, text
        return None, ""

    async def get_thread_state(self, thread_id: str) -> ThreadStateResponse:
        state = await self.graph.aget_state(self._config(thread_id))
        try:
            usage_by_message = await self.usage_repo.get_message_usage(thread_id)
        except Exception:
            # Usage decoration is auxiliary: history must still load.
            logger.exception("读取消息用量失败：thread=%s", thread_id)
            usage_by_message = {}
        messages = self._render_history(
            list((state.values or {}).get("messages") or []),
            usage_by_message,
        )

        pending = self._pending_interrupts(state)
        pending_payload = (
            self._interrupt_payload(pending[0], thread_id) if pending else None
        )
        return ThreadStateResponse(
            thread_id=thread_id,
            messages=messages,
            pending=pending_payload,
            next_nodes=list(getattr(state, "next", ()) or ()),
        )

    @staticmethod
    def _render_history(
        messages: list[AnyMessage],
        usage_by_message: dict[str, dict[str, Any]] | None = None,
    ) -> list[ThreadMessage]:
        """Rebuild each assistant answer as it was streamed, citations included.

        The checkpoint keeps the stable [S-xxxxxxxx] markers; the numeric [1][2]
        markers and their source list are assigned per answer while streaming
        and were never stored. They are re-derived here so a client that
        reloads the page sees the same answer: a new user turn starts a fresh
        registry (numbering from 1), tool artifacts add sources, and every
        assistant text is renumbered against what its turn had cited so far.
        """
        rendered: list[ThreadMessage] = []
        registry = SourceRegistry()
        for message in messages:
            if isinstance(message, HumanMessage):
                registry = SourceRegistry()
                rendered.append(
                    ThreadMessage(
                        role="user",
                        content=truncate(_message_text(message), 10_000),
                        message_id=getattr(message, "id", None),
                    )
                )
            elif isinstance(message, AIMessage):
                text = _message_text(message)
                if not text.strip():
                    continue
                stream = CitationStream(registry)
                content = stream.feed(text) + stream.flush()
                message_id = getattr(message, "id", None)
                rendered.append(
                    ThreadMessage(
                        role="assistant",
                        content=truncate(content, 20_000),
                        message_id=message_id,
                        sources=registry.citations_for(stream.used_ids),
                        usage=(usage_by_message or {}).get(message_id)
                        if message_id
                        else None,
                    )
                )
            elif isinstance(message, ToolMessage):
                registry.add_artifact(message.artifact)
                rendered.append(
                    ThreadMessage(
                        role="tool",
                        content=truncate(_message_text(message), 2_000),
                        tool_name=getattr(message, "name", None),
                        tool_call_id=getattr(message, "tool_call_id", None),
                        message_id=getattr(message, "id", None),
                    )
                )
        return rendered

    async def delete_thread(self, thread_id: str) -> None:
        await self.checkpointer.adelete_thread(thread_id)
        try:
            await self.thread_repo.delete(thread_id)
        except Exception:
            logger.exception("从会话列表删除失败：thread=%s", thread_id)
        async with self._registry_lock:
            self._thread_sources.pop(thread_id, None)
