"""Real-time trace of what the browser-use sub-agent does inside one browse call.

browser-use 1.x dropped its event bus and step callbacks; the only live channel
it documents is its own logger, which writes one INFO line per step (the step
number, the first line of the cell it runs, and the error if that cell raised).
The full record of every step — the whole cell, what the REPL returned, the
tokens it used — exists only in ``result.messages`` once the run returns.

So a trace has two halves: log lines are forwarded as they happen, and the
per-step records follow when the run ends. SSE carries a clipped view of each
record; the saved trace file keeps everything.

Payloads are dicts with a ``type``:

- ``log``: one browser-use log record, as written (``level``, ``logger``, ``t``
  in seconds since the run started, ``message``; ``step`` when the line is a
  step line).
- ``step``: one model response of the run, once it has returned (``step``,
  ``code``, ``text``, ``result``, ``ok``, ``error``, ``usage``).
- ``done``: how the run went (``status``, ``steps``, ``duration_s``, ``usage``,
  ``error``, ``downloads``) and ``trace_file``, where the full trace was saved.
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from app.util.files import write_text_async
from app.util.text import truncate
from app.util.time import format_datetime, utc_now

logger = logging.getLogger(__name__)

Emit = Callable[[dict[str, Any]], None]

# The browse tool raises this graph custom event; ChatService turns it into the
# SSE event of the same name.
TRACE_EVENT = "browser_trace"

BROWSER_LOGGER = "browser_use"
_STEP_LINE = re.compile(r"^step (\d+): ?(.*)$")
_CELL_ERROR = "\nError: "
# What SSE carries of a step; the trace file is unclipped.
_SSE_LIMITS = {"code": 2000, "text": 1500, "result": 1500}


def _text_of(content: Any) -> str:
    """Text parts of a tool return; screenshots (binary parts) are skipped."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(item for item in content if isinstance(item, str))
    return "" if content is None else str(content)


def _usage_of(usage: Any) -> dict[str, int]:
    """Per-request usage in the project's convention: input includes cached tokens.

    browser-use (pydantic-ai) reports the uncached prompt in ``input_tokens``
    and the cache separately, like the Anthropic API.
    """
    base = int(getattr(usage, "input_tokens", 0) or 0)
    cache_read = int(getattr(usage, "cache_read_tokens", 0) or 0)
    cache_write = int(getattr(usage, "cache_write_tokens", 0) or 0)
    output = int(getattr(usage, "output_tokens", 0) or 0)
    prompt = base + cache_read + cache_write
    return {
        "input_tokens": prompt,
        "output_tokens": output,
        "cache_read_tokens": cache_read,
        "cache_creation_tokens": cache_write,
        "total_tokens": prompt + output,
    }


def _last_line(text: str) -> str:
    """The exception line of an error, which may be a whole traceback."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    return lines[-1] if lines else ""


def cell_error(result: str) -> str:
    """The exception line when browser-use appended 'Error: …' to a cell's output.

    The REPL returns a traceback for a cell that raised; its last line is the
    exception, the same text browser-use logs for the step.
    """
    if _CELL_ERROR in result:
        return _last_line(result.rsplit(_CELL_ERROR, 1)[1])
    if result.startswith("Error: "):
        return _last_line(result[len("Error: ") :])
    return ""


def steps_from_messages(
    messages: Any,
    live_steps: dict[int, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """One record per model response: the cell it asked for and what came back.

    `live_steps` are the step lines captured while the run was going, keyed by
    step number. They say when each step ran, and stand in for an error when
    the transcript has no tool result for it (a run that returned no messages).
    """
    live_steps = live_steps or {}
    returns: dict[str, str] = {}
    outcomes: dict[str, str] = {}
    for message in messages or []:
        for part in getattr(message, "parts", ()) or ():
            kind = getattr(part, "part_kind", None)
            call_id = str(getattr(part, "tool_call_id", "") or "")
            if kind in ("tool-return", "retry-prompt"):
                returns[call_id] = _text_of(getattr(part, "content", None))
                # A call that raised, or has to be made again, comes back with
                # the error as its content ('failed' / 'retried'). The deprecated
                # RetryPromptPart is always such a return.
                outcomes[call_id] = (
                    str(getattr(part, "outcome", "success") or "success")
                    if kind == "tool-return"
                    else "retried"
                )

    steps: list[dict[str, Any]] = []
    for message in messages or []:
        if getattr(message, "kind", None) != "response":
            continue
        code = ""
        call_id = ""
        other_tools: list[str] = []
        said: list[str] = []
        for part in getattr(message, "parts", ()) or ():
            kind = getattr(part, "part_kind", None)
            if kind == "tool-call":
                name = str(getattr(part, "tool_name", "") or "")
                if name == "python":
                    args = getattr(part, "args", None)
                    code = (
                        str(args.get("code") or "")
                        if isinstance(args, dict)
                        else _text_of(args)
                    )
                    call_id = str(getattr(part, "tool_call_id", "") or "")
                else:
                    other_tools.append(name)
            elif kind in ("text", "thinking"):
                content = getattr(part, "content", None)
                if isinstance(content, str) and content.strip():
                    said.append(content.strip())
        number = len(steps) + 1
        result = returns.get(call_id, "")
        outcome = outcomes.get(call_id, "success")
        live = live_steps.get(number, {})
        error = cell_error(result)
        if not error and outcome != "success":
            error = _last_line(result) or outcome
        if not error and not result:
            # The transcript has no return for this cell (a run that returned no
            # messages): the error browser-use logged for it is what is left.
            error = str(live.get("error") or "")
        steps.append(
            {
                "step": number,
                "t": live.get("t"),
                "ok": outcome == "success" and not error,
                "error": error or None,
                # Why the call failed when the tool itself refused it (raised,
                # had to be retried, was denied or interrupted). A cell that
                # raised is an ordinary return whose text carries the error:
                # that shows in `error` alone.
                **({"outcome": outcome} if outcome != "success" else {}),
                "code": code,
                "tools": other_tools,
                "text": "\n".join(said),
                "result": result,
                "usage": _usage_of(getattr(message, "usage", None)),
                "model": getattr(message, "model_name", None),
            }
        )
    return steps


def clipped(step: dict[str, Any]) -> dict[str, Any]:
    """The SSE-sized view of a step record."""
    view = dict(step)
    for key, limit in _SSE_LIMITS.items():
        if isinstance(view.get(key), str):
            view[key] = truncate(view[key], limit, suffix="…")
    return view


# For the failure digest: up to three URLs a step touched.
_URL_RE = re.compile(r"https?://[^\s<>\"'）)】\]]+")


def progress_digest(records: list[dict[str, Any]], max_steps: int = 12) -> list[str]:
    """One compact line per step: what the sub-agent said/did and whether it worked.

    Built from the step records, so it works even when the run died mid-way —
    this is what the browse tool hands the main model as "how far it got"
    instead of a bare error string.
    """
    lines: list[str] = []
    for record in records[-max_steps:]:
        number = record.get("step", "?")
        if record.get("ok"):
            head = f"步骤{number} 成功"
        else:
            reason = str(record.get("error") or record.get("outcome") or "未知原因")
            head = f"步骤{number} 失败：{truncate(_last_line(reason), 120)}"
        said = " ".join(str(record.get("text") or "").split())
        detail = said or " ".join(str(record.get("code") or "").split())
        if detail:
            head += f"｜{truncate(detail, 200)}"
        urls: list[str] = []
        for match in _URL_RE.findall(str(record.get("result") or "") + str(record.get("code") or "")):
            url = match.rstrip(".,;:!?，。；：！？、")
            if url not in urls and "login" not in url.lower():
                urls.append(url)
            if len(urls) >= 3:
                break
        if urls:
            head += f"｜访问：{'、'.join(urls)}"
        lines.append(head)
    return lines


class StepLineHandler(logging.Handler):
    """Hands browser-use's log records to the trace, never raising into browser-use."""

    def __init__(self, record: Callable[[logging.LogRecord], None]) -> None:
        super().__init__(level=logging.INFO)
        self._record = record

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._record(record)
        except Exception:  # a trace must not break the browser run
            logger.debug("处理 browser-use 日志失败", exc_info=True)


class BrowseTrace:
    """One browser-use run as the caller sees it: log lines live, step records after."""

    def __init__(self, emit: Emit | None = None) -> None:
        self.logs: list[dict[str, Any]] = []
        self._emit = emit
        self._handler = StepLineHandler(self._on_record)
        self._started = 0.0

    def _on_record(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        entry: dict[str, Any] = {
            "type": "log",
            "level": record.levelname,
            "logger": record.name,
            "t": round(record.created - self._started, 2),
            "message": message,
        }
        step = _STEP_LINE.match(message)
        if step:
            entry["step"] = int(step.group(1))
        self.logs.append(entry)
        self.send(entry)

    def send(self, payload: dict[str, Any]) -> None:
        if self._emit is None:
            return
        try:
            self._emit(payload)
        except Exception:  # a trace must not break the browser run
            logger.debug("转发浏览器轨迹失败", exc_info=True)

    @contextmanager
    def capture(self) -> Iterator[None]:
        """Receive browser-use's own log lines for as long as the run lasts."""
        browser_logger = logging.getLogger(BROWSER_LOGGER)
        previous_level = browser_logger.level
        self._started = time.time()
        browser_logger.addHandler(self._handler)
        # The step lines are INFO: with a quieter setting the trace would be empty.
        browser_logger.setLevel(logging.INFO)
        try:
            yield
        finally:
            browser_logger.removeHandler(self._handler)
            browser_logger.setLevel(previous_level)

    def live_steps(self) -> dict[int, dict[str, Any]]:
        """When each step ran, and the error browser-use logged for it."""
        steps: dict[int, dict[str, Any]] = {}
        for entry in self.logs:
            if "step" not in entry:
                continue
            info: dict[str, Any] = {"t": entry["t"]}
            message = entry["message"]
            if " -> " in message:
                info["error"] = message.rsplit(" -> ", 1)[1]
            steps[entry["step"]] = info
        return steps

    def records(self, messages: Any) -> list[dict[str, Any]]:
        return steps_from_messages(messages, self.live_steps())


async def save_trace(
    directory: Path,
    agent_space: Path,
    payload: dict[str, Any],
) -> str | None:
    """Write the unclipped trace; returns its path relative to agent_space."""
    try:
        stamp = utc_now().strftime("%Y%m%d_%H%M%S")
        path = directory / f"browse_{stamp}_{uuid.uuid4().hex[:8]}.json"
        body = {"created_at": format_datetime(utc_now()), **payload}
        await write_text_async(path, json.dumps(body, ensure_ascii=False, indent=1, default=str))
        return path.relative_to(agent_space).as_posix()
    except OSError:
        logger.exception("保存浏览器轨迹文件失败：%s", directory)
        return None
