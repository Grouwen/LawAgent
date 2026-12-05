from __future__ import annotations

import asyncio
import os
import sys

# Legal consultations and browsing data stay local by default.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")

# psycopg's async driver cannot run on Windows' default ProactorEventLoop.
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())