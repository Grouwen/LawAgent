from __future__ import annotations

import logging

from langchain_core.tools import BaseTool

from app.agent.core.retrieval import build_retriever_tools
from app.agent.tools.ask_user import build_ask_user_tool
from app.agent.tools.browse import build_browse_tool
from app.agent.tools.fetch_url import build_fetch_url_tool
from app.agent.tools.ingest import build_ingest_tool
from app.agent.tools.memory import build_memory_tool
from app.agent.tools.read_image import build_read_image_tool
from app.agent.tools.skills import build_skill_tool
from app.agent.tools.web_search import build_web_search_tool
from app.graph.context.runtime import AgentRuntime

logger = logging.getLogger(__name__)

MAX_EXPOSED_TOOLS = 12


def build_tools(runtime: AgentRuntime) -> list[BaseTool]:
    """Build the tool set.

    Current design intentionally stays under the 12-tool threshold:
      ask_user, browse, web_search, fetch_url, ingest_material, load_skill,
      memory, search_law_library, search_case_library, search_judgment_library,
      read_image.

    If new tools push the count above MAX_EXPOSED_TOOLS, keep the core tools
    (ask_user/browse/retrieval/ingest) and add a `tool_search` tool that
    exposes deferred tool schemas on demand, per the project rules.
    """
    tools: list[BaseTool] = [
        build_ask_user_tool(),
        build_browse_tool(runtime.browser, runtime.settings),
        build_web_search_tool(runtime.tavily, runtime.settings),
        build_fetch_url_tool(runtime.http_client, runtime.settings),
        build_ingest_tool(runtime.ingest),
        build_skill_tool(runtime.skills),
        build_memory_tool(runtime.memory),
        build_read_image_tool(runtime.settings),
        *build_retriever_tools(runtime.repo, runtime.embeddings, runtime.settings),
    ]

    names = [item.name for item in tools]
    if len(set(names)) != len(names):
        raise RuntimeError(f"工具名重复：{names}")
    if len(tools) > MAX_EXPOSED_TOOLS:
        logger.warning(
            "工具数量 %s 超过阈值 %s，应启用 tool_search 渐进式工具披露",
            len(tools),
            MAX_EXPOSED_TOOLS,
        )
    logger.info("已注册 %s 个工具：%s", len(tools), ", ".join(names))
    return tools