from __future__ import annotations

import asyncio
import logging
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from app.agent.core.llm import build_browser_llm
from app.agent.core.prompt import PromptBuilder
from app.config.settings import Settings
from app.schema.document import BrowseResult
from app.schema.usage import TokenUsage
from app.service.browse_trace import BrowseTrace, clipped, progress_digest, save_trace

logger = logging.getLogger(__name__)


class BrowserService:
    """Owns one visible, keep-alive browser in a dedicated worker thread.

    Windows constraint: browser-use needs a ProactorEventLoop (it starts a REPL
    subprocess), while psycopg's async driver needs a SelectorEventLoop. The
    main FastAPI loop therefore stays Selector, and the browser lives on its own
    Proactor loop inside a worker thread.
    """

    def __init__(self, settings: Settings, prompt_builder: PromptBuilder) -> None:
        self.settings = settings
        self.prompt_builder = prompt_builder
        self._browser: Any | None = None
        self._browser_llm: Any | None = None
        self._error: str | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._lifecycle_lock = asyncio.Lock()
        self._run_lock = asyncio.Lock()

    @property
    def available(self) -> bool:
        return (
            self._browser is not None
            and self._error is None
            and self._thread is not None
            and self._thread.is_alive()
        )

    @property
    def error(self) -> str | None:
        return self._error

    def _thread_main(self) -> None:
        if sys.platform == "win32":
            loop = asyncio.ProactorEventLoop()
        else:
            loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._ready.set()
        try:
            loop.run_forever()
        finally:
            try:
                loop.run_until_complete(loop.shutdown_asyncgens())
            finally:
                loop.close()
            logger.info("浏览器工作线程已退出")

    def _submit(self, coro: Any):
        if self._loop is None or not self._loop.is_running():
            raise RuntimeError("浏览器事件循环未运行")
        return asyncio.run_coroutine_threadsafe(coro, self._loop)

    async def _await_future(self, future: Any, timeout: float) -> Any:
        return await asyncio.wait_for(asyncio.wrap_future(future), timeout=timeout)

    async def start(self) -> None:
        async with self._lifecycle_lock:
            if self._thread is not None and self._thread.is_alive():
                if self._browser is not None:
                    return
                # A previous browser start failed but the worker loop is alive:
                # retry on the same worker instead of spawning another thread.
            elif self._thread is not None:
                # A previous worker died; discard its stale references.
                self._thread = None
                self._loop = None
                self._browser = None
                self._browser_llm = None

            try:
                if self._thread is None:
                    self._ready.clear()
                    thread = threading.Thread(
                        target=self._thread_main,
                        name="lawagent-browser",
                        daemon=True,
                    )
                    thread.start()
                    self._thread = thread

                    ready = await asyncio.to_thread(self._ready.wait, 10)
                    if not ready:
                        raise RuntimeError("浏览器工作线程启动超时")

                future = self._submit(self._start_browser())
                await self._await_future(future, timeout=90)
                self._error = None
                logger.info(
                    "浏览器已启动：kind=%s headless=%s profile=%s",
                    self.settings.browser_kind,
                    self.settings.browser_headless,
                    self.settings.browser_user_data_dir,
                )
            except Exception as exc:
                self._browser = None
                self._error = str(exc)
                logger.exception("浏览器启动失败，browse 工具将不可用")

    async def _start_browser(self) -> None:
        from browser_use import Browser

        if self.settings.browser_kind == "chrome" and not self.settings.browser_profile:
            raise ValueError(
                "BROWSER_KIND=chrome 时必须设置 BROWSER_PROFILE；"
                "若要使用独立的持久化目录，请使用 chromium"
            )

        options: dict[str, Any] = {
            "kind": self.settings.browser_kind,
            "headless": self.settings.browser_headless,
            "keep_alive": True,
        }
        if self.settings.browser_kind == "chromium":
            options["user_data_dir"] = self.settings.browser_user_data_dir
        else:
            options["profile"] = self.settings.browser_profile
        if self.settings.browser_executable_path:
            options["executable_path"] = self.settings.browser_executable_path

        browser = Browser(**options)
        await browser.start()
        self._browser = browser

    async def _stop_browser(self) -> None:
        browser = self._browser
        self._browser = None
        if browser is not None:
            await browser.stop(downloads_dir=self.settings.downloads_dir)

    async def close(self) -> None:
        async with self._lifecycle_lock:
            if self._loop is None and self._thread is None:
                return
            try:
                if self._loop is not None and self._loop.is_running():
                    future = self._submit(self._stop_browser())
                    await self._await_future(future, timeout=30)
                    logger.info("浏览器已关闭")
            except Exception:
                logger.exception("关闭浏览器失败")
            finally:
                if self._loop is not None and self._loop.is_running():
                    self._loop.call_soon_threadsafe(self._loop.stop)
                if self._thread is not None:
                    await asyncio.to_thread(self._thread.join, 10)
                self._loop = None
                self._thread = None
                self._browser = None
                self._browser_llm = None

    async def run_task(
        self,
        task: str,
        start_url: str | None = None,
        site: str | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> BrowseResult:
        """Run one sub-agent task.

        `on_event` receives the trace while the run is going and when it ends
        (see app.service.browse_trace); browser-use calls it on the worker thread.
        """
        async with self._run_lock:
            if not self.available:
                await self.start()
            if not self.available:
                return BrowseResult(
                    status="error",
                    text="",
                    error=f"浏览器未启动：{self._error or '未知原因'}",
                )

            full_task = self.prompt_builder.build_browse_task(
                task=task,
                start_url=start_url,
                site=site,
            )
            try:
                future = self._submit(self._run_task_worker(full_task, on_event))
                return await self._await_future(
                    future,
                    timeout=self.settings.browser_timeout_seconds + 30,
                )
            except Exception as exc:
                logger.exception("浏览任务执行失败")
                return BrowseResult(status="error", text="", error=f"浏览任务失败：{exc}")

    async def _run_task_worker(
        self,
        full_task: str,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> BrowseResult:
        from browser_use import Agent

        browser = self._browser
        if browser is None:
            return BrowseResult(status="error", text="", error="浏览器实例不存在")

        if self._browser_llm is None:
            self._browser_llm = build_browser_llm(self.settings)

        agent = Agent(
            task=full_task,
            llm=self._browser_llm,
            browser=browser,
            workspace=self.settings.agent_space_dir,
            judge=False,
        )
        started = time.monotonic()
        trace = BrowseTrace(on_event)
        try:
            with trace.capture():
                result = await agent.run(
                    max_steps=self.settings.browser_max_steps,
                    timeout=self.settings.browser_timeout_seconds,
                )
        except Exception as exc:
            logger.exception("浏览子代理执行失败")
            error = f"浏览子代理失败：{exc}"
            failed = SimpleNamespace(
                status="error",
                steps=0,
                duration_s=time.monotonic() - started,
                usage={},
                cost_usd=None,
                success=None,
            )
            summary = await self._close_trace(trace, full_task, failed, error)
            return BrowseResult(status="error", text="", error=error, trace=summary)

        downloads: list[str] = []
        for path in getattr(result, "downloads", []) or []:
            try:
                resolved = Path(path).resolve()
                if resolved.is_file() and resolved.is_relative_to(
                    self.settings.agent_space_dir.resolve()
                ):
                    downloads.append(
                        resolved.relative_to(self.settings.agent_space_dir.resolve()).as_posix()
                    )
            except OSError:
                continue

        text = result.final_result() or getattr(result, "text", "") or ""
        status = getattr(result, "status", "unknown")
        error = getattr(result, "error", None)
        if status != "completed":
            error = error or f"浏览器任务未完成（status={status}）"

        usage = dict(getattr(result, "usage", {}) or {})
        cost_usd = getattr(result, "cost_usd", None)
        duration_ms = int((getattr(result, "duration_s", 0) or 0) * 1000)
        logger.info(
            "浏览任务完成：status=%s steps=%s downloads=%s usage=%s",
            status,
            getattr(result, "steps", None),
            len(downloads),
            usage,
        )
        summary = await self._close_trace(trace, full_task, result, error, downloads)
        return BrowseResult(
            status=status,
            text=text,
            downloads=downloads,
            error=error,
            usage=usage,
            cost_usd=cost_usd,
            duration_ms=duration_ms,
            trace=summary,
        )

    async def _close_trace(
        self,
        trace: BrowseTrace,
        task: str,
        result: Any,
        error: str | None,
        downloads: list[str] | None = None,
    ) -> dict[str, Any]:
        """End of a run: forward the step records, save the whole trace, report done.

        Returns the run summary for the browse artifact; `{}` when tracing failed,
        which must never fail the browse itself.
        """
        downloads = downloads or []
        try:
            records = trace.records(getattr(result, "messages", None))
            summary: dict[str, Any] = {
                "type": "done",
                "status": getattr(result, "status", "error"),
                "steps": int(getattr(result, "steps", 0) or 0) or len(records),
                "duration_s": round(float(getattr(result, "duration_s", 0) or 0), 2),
                "usage": TokenUsage.from_browser_usage(
                    getattr(result, "usage", None),
                    cost_usd=getattr(result, "cost_usd", None),
                ).to_dict(),
                "success": getattr(result, "success", None),
                "error": error,
                "downloads": downloads,
            }
            summary["usage"]["model"] = self.settings.effective_browser_llm_model
            # On a failed run this is what the browse tool reports to the main
            # model as "how far the sub-agent got", instead of a bare error.
            summary["progress"] = progress_digest(records) if error else []
            trace_file = await save_trace(
                self.settings.browse_trace_dir,
                self.settings.agent_space_dir,
                {
                    "task": task,
                    "status": summary["status"],
                    "steps": summary["steps"],
                    "duration_s": summary["duration_s"],
                    "usage": summary["usage"],
                    "success": summary["success"],
                    "error": error,
                    "downloads": downloads,
                    "text": str(getattr(result, "text", "") or ""),
                    "logs": trace.logs,
                    "step_records": records,
                },
            )
            for record in records:
                trace.send({"type": "step", **clipped(record)})
            trace.send({**summary, "trace_file": trace_file})
            reported = {key: value for key, value in summary.items() if key != "type"}
            return {**reported, "trace_file": trace_file}
        except Exception:
            logger.exception("整理浏览器轨迹失败")
            return {}

    def status(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "error": self._error,
            "kind": self.settings.browser_kind,
            "headless": self.settings.browser_headless,
            "user_data_dir": str(self.settings.browser_user_data_dir),
            "worker_alive": bool(self._thread and self._thread.is_alive()),
        }