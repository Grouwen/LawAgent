# LawAgent Agent 设计说明

> 这是给维护者看的设计说明，不会发送给模型。运行时发送的上下文是
> `app/agent/Agent.md`（运行环境说明，位于 system 消息最前）和
> `prompts/system.jinja2`（行为规则）。

本文件描述 agent 的编排、工具、技能、记忆、来源引用与流式协议。代码入口：

- `app/agent/agents/graph.py`：LangGraph 图编排
- `app/graph/nodes/agent.py`：ReAct 的模型调用节点
- `app/graph/nodes/routing.py`：工具路由与轮次上限
- `app/agent/tools/registry.py`：工具装配
- `app/service/chat_service.py`：SSE 流、中断/恢复、引用重写
- `prompts/system.jinja2`：系统提示词
- `app/agent/skills/*/SKILL.md`：渐进式披露的技能

## 1. 总体范式

采用 ReAct + LangGraph 状态图：

```
START
  │
  ▼
agent ──(有 tool_calls)──> tools ──> agent
  │                         │
  │(无 tool_calls)          │(中断)
  ▼                         ▼
 END                     question（SSE）→ 客户端 /resume
```

- 模型：`langchain_anthropic.ChatAnthropic`，请求体为 Anthropic Messages API 格式；`LLM_BASE_URL` 可指向任何兼容服务。
- 编排：`StateGraph` + `ToolNode` + `AsyncPostgresSaver` checkpoint。
- 全异步：模型、工具、数据库、HTTP、浏览器均使用 async API；PDF/DOCX 解析等 CPU/阻塞任务放到线程池。
- 轮次上限：默认 12 轮 LLM/工具循环。达到上限时 `limit` 节点先为未执行的 tool_call 补上 ToolMessage，再调用一次**不绑定工具**的模型，基于已有材料生成阶段性结论；总结调用失败时给用户可读的兜底提示，保证下一轮历史合法。

## 2. 状态与持久化

`app/graph/state/agent_state.py`：

```python
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    iterations: int       # 本轮工具循环次数，新一轮对话重置
    user_id: str
    turn_id: str          # 一个用户 turn 一个 id；ask_user 恢复时沿用，token 用量按它汇总
```

- 对话历史按 `thread_id` 持久化在 PostgreSQL（`langgraph-checkpoint-postgres`）。
- 每轮只把最近 `AGENT_MAX_HISTORY_TURNS` 个用户 turn 送入模型；按 turn 截断，避免留下孤立的 ToolMessage。
- 跨会话长期信息放在文件记忆，不依赖 checkpoint。

## 3. 工具（10 个）

| 工具 | 作用 | 关键约束 |
|---|---|---|
| `ask_user` | 关键事实缺失时向用户提问 | 内部调用 `interrupt()`；`question` 是 1-3 个问题的数组，`options` 是逐题对应的数组；必须单独调用 |
| `browse` | 用同一个可见浏览器执行检索/打开/提取/下载 | `Browser(keep_alive=True)`；登录墙返回 `LOGIN_REQUIRED`；下载落在 `agent_space/downloads` |
| `web_search` | Tavily 联网搜索 | 只能作为线索；法条须回官方原文核实 |
| `fetch_url` | httpx 抓取官方页面/JSON/PDF/DOCX | 域名白名单、公网地址、大小上限、拒绝 Cookie/Authorization 头 |
| `ingest_material` | 切块、embedding、写入 pgvector | 必须提供官方 `source_url`；按 URL + 内容哈希幂等更新 |
| `load_skill` | 按需加载技能全文/技能内参考文件 | 系统提示只暴露 name + description |
| `memory` | 读写长期记忆文件 | 路径限制在 `agent_space/memories`；拒绝越界 |
| `search_law_library` | 法规向量检索 | LangChain `create_retriever_tool`，返回来源块 + artifact |
| `search_case_library` | 案例向量检索 | 同上，`doc_type=case` |
| `search_judgment_library` | 裁判文书向量检索 | 同上，`doc_type=judgment` |

工具数量当前为 10，低于 12 的阈值。若后续新增导致超过 12 个：

1. 保留核心工具：`ask_user`、`browse`、检索三件套、`ingest_material`；
2. 增加 `tool_search` 工具，只暴露工具名/描述/参数 schema；
3. 模型命中后再把对应工具加入下一轮 `bind_tools`。

`app/agent/tools/registry.py` 已保留该扩展点的说明与数量告警。

## 4. 技能（渐进式披露）

技能遵循 Agent Skills 约定：每个目录一个 `SKILL.md`，YAML frontmatter 至少包含 `name` 和 `description`。

启动时 `SkillService` 只解析 frontmatter；系统提示只注入技能索引。模型需要具体步骤时调用 `load_skill(name)`，才读取正文。这样避免把三个站点的操作细节一次性塞进上下文。

当前技能：

- `legal-consultation`：事实清单、争点拆解、检索顺序、结论分层
- `law-database`：国家法律法规数据库操作
- `case-database`：人民法院案例库操作（含登录）
- `judgment-database`：中国裁判文书网操作（含登录与反爬）
- `source-provenance`：来源、时效、版本冲突、重新抓取
- `memory-management`：长期记忆的读写边界

新增技能只需新建 `app/agent/skills/<kebab-name>/SKILL.md`，无需改代码。

## 5. 浏览器与登录

- 应用启动时创建唯一 `Browser(kind="chromium", headless=False, keep_alive=True, user_data_dir="browser_profile")`，整个进程复用。
- **Windows 关键设计**：browser-use 需要 ProactorEventLoop（它要启动 REPL 子进程），而 psycopg 异步驱动需要 SelectorEventLoop。两者不能共用一个循环，因此浏览器独占一个 `lawagent-browser` 工作线程，线程内显式创建 `ProactorEventLoop`；FastAPI/数据库继续运行在 Selector 主循环。`BrowserService` 只是跨线程门面，用 `run_coroutine_threadsafe` 提交浏览任务。
- 关闭应用时显式 `browser.stop()` 并停止工作线程，浏览器进程和 profile 锁会正常释放。
- 浏览子代理（browser-use `Agent`）使用 Pydantic AI 的 `AnthropicModel`，因此支持自定义 `base_url`；也可通过 `BROWSER_LLM_PROVIDER=openai` 使用 OpenAI 兼容端点。
- **`BROWSER_CONTEXT_WINDOW` 是必填项**：浏览子代理模型的上下文窗口（token）。它通过 pydantic-ai 的**部分 profile 覆盖**传给模型（`ModelProfile(context_window=...)`，只覆盖这一项，保留工具/图片等能力推断），browser-use 据此按“65% 窗口”触发历史压缩，并按 4 字符/token 计算字符预算。留空、缺失或小于 4096 都会在启动时抛 `ValidationError`，应用不会启动。填得比真实窗口大，压缩会更晚、浏览更贵。
- 浏览 prompt 要求子代理遇到登录/扫码/验证码墙时立即输出 `LOGIN_REQUIRED: ...`，不得输入凭证。
- 主 agent 收到后调用 `ask_user`，让用户在可见浏览器里手动登录；登录状态由 `browser_profile/` 持久化。
- 用户确认后重试同一浏览任务；选择跳过时改用公开来源，并说明覆盖范围受限。
- `browse` 的下载文件由浏览器写入 `agent_space/downloads`，工具返回相对路径，主 agent 再用 `ingest_material` 入库。
- **子代理执行轨迹（实时）**：`browse` 运行期间，子代理的每一步以 SSE `browser_trace` 事件实时推给客户端；调用结束时补发完整的逐步记录，并把整份轨迹存到 `agent_space/browse_traces/browse_<时间>_<id>.json`。browser-use 1.x 取消了事件总线和步骤回调，官方的实时通道只有日志，所以实时部分是它自己写的步骤行（步骤号、该步代码的首行、报错）；完整的代码、返回内容和每步 token 要等运行结束才拿得到。实现见 `app/service/browse_trace.py`。
- 默认设置 `ANONYMIZED_TELEMETRY=false`，避免浏览 URL 等信息被遥测；如需开启，启动前显式设置该环境变量。

## 6. 记忆

采用 Claude 风格的文件记忆 + checkpoint：

- `agent_space/memories/CORE.md`：精简用户画像与稳定偏好，系统每次调用都会加载（截断 4000 字符）。
- 主题文件：`cases/*.md`、`preferences/*.md` 等，需要时通过 `memory` 工具查看。
- 单个 `memory` 工具支持 `view/create/str_replace/insert/delete/rename`。
- 路径通过 `resolve_under` 限制在记忆根目录，拒绝 `..`、绝对路径和符号链接逃逸。
- 不保存密码、验证码、身份证号、银行卡号等敏感凭证；第三方敏感信息需用户同意。

## 7. 数据与来源

### 入库

`ingest_material` 支持 `file_path` 或 `text`，必须提供官方 `source_url`。流程：

1. 规范化文本、计算全文哈希；
2. 法规按“第X条”切块，案例/文书按段落和中文标点递归切块；
3. 批量调用 OpenAI 兼容 embedding；
4. `legal_documents` 按 `source_url` 唯一，`legal_chunks` 按 `(document_id, chunk_index)` 唯一；
5. 内容未变化时只刷新 `fetched_at`，不重复向量化；
6. 内容变化时删除旧 chunk、重建索引。

### 检索

`LegalRetriever` 使用 pgvector 余弦相似度：

```sql
1 - (embedding <=> query_vector) AS score
```

结果 Document 的 `page_content` 包含：

- `[S-xxxxxxxx]` 稳定来源 ID
- 标题、条号、类型、来源站点、法律状态
- 公布日期、施行日期、抓取时间
- 官方原文链接、相似度、原文

artifact 中保留完整 metadata，供 SSE 收集。

### 引用

1. 模型在回答中使用工具结果里的 `[S-xxxxxxxx]`；
2. `CitationStream` 流式识别标记，按首次出现顺序重编号为 `[1][2]`；
3. 未知/伪造标记替换为 `[来源未核]`，并记录警告；
4. 流结束后发送 `citations` 事件（结构化来源数组）；
5. 最后一个 AI 消息是最终答案的权威文本，`final` 事件携带重写后的完整内容。

来源注册表按 thread 保存在进程内，并在 resume 时从 checkpoint 的 `ToolMessage.artifact` 兜底恢复，避免 `ask_user` 中断后来源丢失。

## 8. SSE 协议

### 请求

`POST /api/v1/chat/stream`

```json
{"message": "用户问题", "thread_id": "可选", "user_id": "default"}
```

`POST /api/v1/chat/resume`

```json
{"thread_id": "必填", "answer": "用户回答；单个字符串，或按问题顺序的字符串数组", "interrupt_id": "可选，pending 有多个时必填"}
```

### 事件

| event | 关键字段 | 说明 |
|---|---|---|
| `thread` | `thread_id`, `turn_id` | 会话标识与本轮 turn 标识 |
| `assistant_start` | `segment` | 一段模型输出开始 |
| `token` | `content`, `segment` | 流式文本，已重编号引用 |
| `thinking` | `content`, `segment` | 模型思考过程的增量；只实时推送，不进入 final/历史 |
| `tool_start` | `run_id`, `name`, `input` | 工具开始，input 截断 |
| `tool_end` | `run_id`, `name`, `success`, `output`, `duration_ms`, `sources_added`, `usage` | 工具返回；`usage` 只在该工具消耗了 token 时出现（见第 10 节） |
| `tool_error` | `run_id`, `name`, `success=false`, `error`, `duration_ms` | 工具失败，模型会收到错误并尝试修正 |
| `question` | `interrupt_id`, `kind`, `question[]`, `options[][]`, `allow_free_text`, `thread_id`, `turn_id` | 等待用户回答；`question` 是问题数组，`options[i]` 是第 i 个问题的选项（没有则为空数组）；流随后结束 |
| `usage` | `thread_id`, `turn_id`, `main_llm`, `browser_llm`, `embedding`, `total`, `embedding_estimated` | 本轮截至当前的 token 用量；在 `final`/`done` 之前发送，中断、出错时也会发送 |
| `browser_trace` | `run_id`, `seq`, `type`, … | browse 子代理的执行轨迹，只在 `browse` 运行期间及其结束瞬间出现（见下） |
| `final` | `message_id`, `content`, `thread_id`, `turn_id` | 最终完整回答（权威文本） |
| `citations` | `sources[]` | 按 [1][2] 编号的结构化来源 |
| `done` | `interrupted`, `finish_reason`, `thread_id`, `turn_id` | 流结束；可能为 completed/interrupted/error |
| `error` | `message`, `error_type`, `thread_id`, `turn_id` | 执行错误 |

- 长工具调用期间每 15 秒发送 `: ping` 注释心跳。
- `thinking` 只实时推送模型的思考增量，不进入 `final`、`citations`、历史或 checkpoint；`segment` 与同一段回答的 `token` 一致。
- `token` 是增量渲染；`final` 是完整文本，前端应以 `final` 覆盖最后一条 assistant 消息。
- 工具失败不会中断图：`ToolNode(handle_tool_errors=True)` 会把错误作为 ToolMessage 交给模型，SSE 同时推送 `tool_error`。

`browser_trace` 的 `run_id` 与对应 `browse` 调用的 `tool_start` / `tool_end` 相同，`seq` 在该次调用内从 1 递增，前端可据此把轨迹挂在工具调用下面。三种 `type`：

| `type` | 何时 | 关键字段 |
|---|---|---|
| `log` | 运行中，实时 | `level`, `message`, `t`（运行开始后的秒数）；是步骤行时带 `step` |
| `step` | 运行结束后，每个模型响应一条 | `step`, `t`（纯文字回复的一步为 `null`）, `code`（让 REPL 执行的整段代码）, `text`（模型的文字/思考）, `result`（REPL 返回）, `ok`, `error`, `usage`（口径同第 10 节）；`outcome` 只在工具调用本身被拒时出现（抛异常、重试、拒绝、中断） |
| `done` | 最后一条 | `status`, `steps`, `duration_s`, `usage`, `error`, `downloads`, `trace_file`（相对 `agent_space` 的路径） |

- `log` 就是 browser-use 写进 `browser_use` logger 的那一行，形如 `step 3: 1/0 -> ZeroDivisionError: division by zero`；重试、上下文压缩等以 `WARNING` 出现。
- SSE 里的 `code` / `text` / `result` 是裁剪过的（2000 / 1500 / 1500 字符）；完整内容在 `trace_file` 指向的 JSON 里，其中 `step_records` 未裁剪，另含 `logs`、`task` 和最终 `text`。
- 一个 `step` 对应一次模型响应：模型只回复文字（交付结果）也算一步，此时 `code` 为空、`text` 有内容。

## 9. 线程接口

- `GET /api/v1/chat/threads?limit=50&offset=0&user_id=`：会话列表，按最近活动倒序。返回 `thread_id`、`title`、`preview`、`turns`、`pending`、`created_at`、`updated_at` 与 `total`。
- `GET /api/v1/chat/threads/{thread_id}`：会话历史与 pending 问题。
  - assistant 消息带 `sources`，与 SSE `citations` 事件同结构（`index`、`marker`、`source_id`、标题、链接、原文等）。
  - assistant 消息带 `usage`，与 SSE `usage` 事件同结构（`turn_id`、三类组件、`total`、`embedding_estimated`）。它按 `usage_events.message_id` 关联到本轮最终回答：中断轮在恢复完成后把中断部分的 `message_id` 补写成最终回答的 id，因此历史里的用量是整轮合计；没有 `final` 的轮次（出错、断开）不带 `usage`，其消耗仍计入总账。
  - checkpoint 里存的是稳定的 `[S-xxxxxxxx]` 标记；数字 `[1][2]` 是流式输出时按答案分配的。历史接口按同样的规则重建：每个用户 turn 重置来源表（编号从 1 开始），`ToolMessage.artifact` 补充来源，每段 assistant 文本重新编号。因此刷新页面后引用的编号和来源列表与当时一致。
  - checkpoint 会把 `Document` 序列化成 `{"metadata": ..., "page_content": ...}` 字典，来源重建同时兼容这种形态（`SourceRegistry.add_artifact`）。
- `DELETE /api/v1/chat/threads/{thread_id}`：删除 checkpoint、会话目录行与会话来源注册表。
- `GET /api/v1/health`：数据库、浏览器、模型配置、工具/技能、知识库统计。

会话目录存 `chat_threads` 表（`app/repository/thread_repository.py`）：每轮开始记标题（首条用户消息）、轮次并清除 pending，结束时更新预览与 pending。升级前已有的会话不在表里，第一次列列表时会从 `checkpoints` 表采纳：排序时间取自时间有序的 UUIDv6 checkpoint id，标题/预览在真正列到该页时从 state 补齐。目录写入失败只记日志，不影响对话。

## 10. Token 用量统计

每个用户 turn 记录三类消耗，写入 PostgreSQL 表 `usage_events`，跨会话累计。代码：`app/schema/usage.py`（归一化与汇总）、`app/repository/usage_repository.py`（落库与聚合）、`app/util/tokens.py`（估算）。

| component | 数据来源 | 精确 / 估算 |
|---|---|---|
| `main_llm` | 主模型每次请求返回的 usage | 精确 |
| `browser_llm` | browse 子代理，browser-use 自带的用量统计 | 精确 |
| `embedding` | 检索、入库时送进 embedding 的文本 | 估算 |

- **主模型**：读取流式响应里的 usage 块，每个字段取“最近一次非零值”，而不是把各块相加。Anthropic 风格的流会在 `message_start` 和 `message_delta` 重复上报累计值：官方 API 首块给 prompt、末块给 output；部分兼容网关首块是预估的 prompt、末块才是计费的 prompt。直接相加会把 prompt 算两遍。
- **浏览器子代理**：browser-use 报告的 `input` 不含缓存 token，入库时加上 `cache_read` / `cache_write` 得到完整 prompt 大小。`cost_usd` 只在 browser-use 认识该模型价格时有值，否则为 `null`。
- **Embedding**：embedding 接口不返回 usage，按输入文本估算并标记 `estimated=true`。检索每次调用估算一条 query，入库估算全部切块。估算默认用 tiktoken（`cl100k_base`）；编码表不可用时按字符数估算，`/health` 的 `usage.embedding_tokenizer` 显示实际用的是哪一种。
- **估算兜底**：主模型接口完全不返回 usage 时，按请求消息和回复本地计数并标记 `estimated=true`。流式输出中途被取消或断掉时同理（这类请求接口照样计费）。
- **turn 的划分**：`turn_id` 随 `thread` 事件返回。`ask_user` 中断时先写入一次（`metadata.phase=interrupted`），恢复后在同一个 `turn_id` 下继续写入，按 `turn_id` 汇总就是整轮用量。
- **回答归属**：`usage_events.message_id` 指向本轮最终 assistant 消息。`completed` 时传入 checkpoint 里该消息的 id；同一事务里先把该 `turn_id` 下 `message_id IS NULL` 的行补写成它（覆盖中断前写入的部分），再插入本次行。历史接口按 `(thread_id, message_id)` 聚合，把结果挂到对应回答上。升级前的行没有 `message_id`，只计入汇总，不挂到消息。
- **写入时机**：中断、完成、出错、客户端断开各写一次；写入失败只记日志，不影响回答。

用量对象（`TokenUsage`）的字段：

| 字段 | 含义 |
|---|---|
| `input_tokens` | 完整 prompt 大小，**含**缓存 token |
| `cache_read_tokens` / `cache_creation_tokens` | `input_tokens` 的子集，不另行相加 |
| `output_tokens` | 输出 token |
| `total_tokens` | `input_tokens + output_tokens` |
| `requests` | 请求次数 |
| `duration_ms` | 该组件本轮累计耗时（估算项为 `null`） |
| `cost_usd` | 仅 browser-use 认识模型价格时有值 |
| `model` | 接口实际报告的模型名，没有时用配置名 |
| `estimated` | `true` 表示全部或部分为估算 |

接口：

- `GET /api/v1/usage/summary?days=7`：全局累计（跨会话），`days` 为空表示全部历史。返回 `total`、`by_component`、`by_model`。
- `GET /api/v1/usage/threads/{thread_id}?limit=50`：单个会话的汇总与最近 N 轮明细。会话没有用量记录时返回 404。

SSE 的 `usage` 事件用于在每轮结束时更新“本轮消耗”，`/usage/summary` 用于展示累计。`browse` 一次任务的消耗通常远大于其他部分（实测一次 41 步的任务约 114 万 token，占该轮的 92%），前端应单独标出；逐步的用量见 `browser_trace` 的 `step` 记录。

## 11. 错误处理与限制

- 模型鉴权失败、embedding 维度不一致、工具异常都会以 `error`/`tool_error` 事件返回，不会让 SSE 连接无响应。
- 同一 thread 同时只允许一个运行；重复请求返回错误事件。
- 单轮最多 `AGENT_MAX_ITERATIONS` 次工具调用。
- 单个文档最多 `MAX_CHUNKS_PER_DOCUMENT` 个切块。
- 向量维度首次建表后固定；修改 `EMBEDDING_DIM` 需要重建表/索引。
- `ask_user` 不能和其他工具并行调用；系统提示已约束，恢复时 ToolNode 会重放该节点的工具调用。

## 12. Windows 双事件循环

Windows 上存在两个互相冲突的要求：

- browser-use 1.x 需要 `ProactorEventLoop`（它要启动 REPL 子进程）；
- psycopg 异步驱动不能运行在 `ProactorEventLoop`，需要 `SelectorEventLoop`。

因此项目采用双循环：

1. **主循环（FastAPI + LangGraph + psycopg）**：SelectorEventLoop。
   - `app/__init__.py` 在导入时设置 `WindowsSelectorEventLoopPolicy`（脚本/测试）；
   - `app/core/loop.py:selector_loop_factory` 供 uvicorn 使用；
   - `uv run python -m app.main` 已内置该 loop factory；
   - 如果直接用 uvicorn CLI，需要加 `--loop app.core.loop:selector_loop_factory`。
2. **浏览器工作线程**：`BrowserService` 创建 `lawagent-browser` 线程，线程内显式创建 `ProactorEventLoop`，Browser 与 browser-use Agent 全部在该线程中运行；主循环通过 `asyncio.run_coroutine_threadsafe` 提交任务并等待结果。

这样既满足“同一个 keep_alive 可见浏览器实例”，又不牺牲异步数据库/checkpoint。

## 13. 扩展指南

### 新增工具

1. 在 `app/agent/tools/` 新建模块，使用 `@tool` 定义 Pydantic args schema；
2. 在 `build_tools()` 注册；
3. 工具应返回可读文本；需要引用时用 `response_format="content_and_artifact"` 返回 `(content, {"sources": [...]})`；
4. 工具若自己调用了模型或 embedding，在 artifact 里带上 `usage`（`component` 为 `browser_llm` 或 `embedding`，写法见 `browse.py` / `ingest.py`），它会被计入第 10 节的用量；
5. 更新 `Agent.md` 工具表；若总数超过 12，按第 3 节启用 `tool_search`。

### 新增技能

1. 新建 `app/agent/skills/<kebab-name>/SKILL.md`；
2. frontmatter 必须有 `name`、`description`；
3. 正文写可执行步骤、字段清单、失败/登录处理；
4. 不需要改注册代码，重启后自动加载。

### 新增数据源

1. 先判断是否需要登录；需要登录的走 `browse`，公开 API 的走 `fetch_url`；
2. 写一个站点技能，给出官方 URL、检索路径、字段清单；
3. 用 `ingest_material` 入库，`doc_type` 选 `law/case/judgment/other`；
4. 在 `FETCH_ALLOWED_DOMAINS` 中加入域名（仅 `fetch_url`）。