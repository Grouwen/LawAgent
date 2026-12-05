from __future__ import annotations

import asyncio
import sys


def selector_loop_factory(use_subprocess: bool = False) -> asyncio.AbstractEventLoop:
    """Uvicorn custom loop factory that avoids Windows' ProactorEventLoop.

    Uvicorn treats a custom `--loop module:callable` as a loop factory and calls
    it with no arguments, unlike its built-in factories. Return an instance.
    """
    _ = use_subprocess
    if sys.platform == "win32":
        return asyncio.SelectorEventLoop()
    return asyncio.new_event_loop()