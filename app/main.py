from __future__ import annotations

import uvicorn

from app.api.app import create_app
from app.config.settings import get_settings

settings = get_settings()
app = create_app()


if __name__ == "__main__":

    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        loop="app.core.loop:selector_loop_factory",
    )