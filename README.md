# LawAgent

对话式法律咨询 Agent。风格参考直播间律师答疑：**先问清事实，再给结论、依据和行动建议**。

面向个人使用、可自行部署、可开源。当前只提供后端 API（SSE 流式），不包含前端。

## 特性

- **ReAct + LangGraph**：工具循环、状态持久化、可中断/恢复的多轮咨询。
- **可溯源**：法规、案例、裁判文书入库时记录官方 URL、公布/施行日期、法律状态、抓取时间；回答中的 `[1][2]` 引用会附带结构化来源。
- **渐进式技能**：系统只暴露技能名和简介，模型需要时再加载完整站点操作步骤（Agent Skills 约定）。
- **三站接入**：国家法律法规数据库、人民法院案例库、中国裁判文书网；需要登录的站点使用可见浏览器，登录凭证保存在 `browser_profile/`。
- **按需入库**：浏览器/httpx 获取官方原文 → 切块 → embedding → pgvector；内容未变化时只刷新抓取时间。
- **全异步**：FastAPI + LangGraph + psycopg async + httpx + browser-use。
- **SSE 可观测**：流式 token、工具开始/成功/失败、耗时、来源新增数量、待回答问题、最终引用列表。
- **Token 用量统计**：每轮按主模型 / 浏览器子代理 / embedding 三类记录用量，写入 PostgreSQL 跨会话累计；SSE 推送本轮用量，REST 接口查询全局累计与会话明细。
- **子代理可见**：`browse` 运行期间，浏览器子代理每做一步就实时推送一条 `browser_trace` 事件；调用结束后给出完整的逐步记录，并把整份轨迹存档到 `agent_space/browse_traces/`。
- **长期记忆**：Claude 风格文件记忆（`CORE.md` + 主题文件）+ PostgreSQL checkpoint。

## 技术栈

| 层 | 选型 |
|---|---|
| API | FastAPI + Uvicorn + SSE |
| Agent | LangGraph + LangChain Anthropic 兼容 ChatModel |
| 数据库 | PostgreSQL + pgvector（向量 + checkpoint） |
| Embedding | OpenAI 兼容接口（推荐中文用 bge-m3，1024 维） |
| 浏览器 | browser-use 1.x，可见 Chrome，`keep_alive=True` 单例；独立 Proactor 工作线程 |
| 搜索 | Tavily |
| 模板/配置 | Jinja2 + pydantic-settings + .env |

## 目录

```
app/
├── api/            FastAPI app、路由
├── service/        聊天、入库、记忆、技能、浏览器服务
├── agent/
│   ├── core/       LLM、embedding、retrieval、prompt、citation
│   ├── tools/      10 个工具
│   ├── skills/     6 个渐进式技能
│   ├── agents/     LangGraph 图编排
│   └── Agent.md    运行环境说明（发送给模型，位于 system 消息最前）
├── graph/          state / nodes / runtime context
├── repository/     pgvector 表、文档仓储、token 用量
├── schema/         API/数据模型
├── util/           文本切块、路径安全、时间、文件解析、token 估算
├── test/           单元与假模型集成测试
└── main.py         启动入口
prompts/
├── system.jinja2   行为规则（紧随运行环境说明之后）
└── browse_task.jinja2  浏览子代理任务模板
docs/
└── architecture.md 维护者设计说明（不发送给模型）
agent_space/        下载文件、长期记忆、浏览轨迹（browse_traces/）
browser_profile/    浏览器登录凭证（不要提交）
logs/               运行日志
```

## 提示词分层

| 文件 | 作用 | 是否发给模型 |
|---|---|---|
| `app/agent/Agent.md` | 运行环境说明：工具结果怎么来、用户看到什么、数据边界 | 是，作为 system 消息的第一个文本块 |
| `prompts/system.jinja2` | 行为规则：角色、咨询流程、引用、安全边界 | 是，紧随运行环境说明之后 |
| `app/agent/skills/*/SKILL.md` | 站点操作步骤 | 按需，模型调用 `load_skill` 时加载 |
| `agent_space/memories/CORE.md` | 跨会话用户记忆 | 是，渲染进 `system.jinja2` |
| `docs/architecture.md` | 维护者设计说明 | 否 |

Anthropic Messages API 只接受一条开头的 system 消息，所以 `Agent.md` 和 `system.jinja2` 合并为同一条 system 消息的两个文本块，顺序固定：运行环境说明在前，行为规则在后。这样静态部分形成稳定的提示词前缀，也避免两条独立 system 消息被库提升或拒绝。

## 快速开始

### 0. 前置条件

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- Docker Desktop（用于 PostgreSQL + pgvector）
- 本机 Chrome/Chromium/Edge（browser-use 会自动查找）

### 1. 安装依赖

```bash
uv sync
```

### 2. 配置环境变量

Windows:

```bat
copy .env.example .env
```

macOS/Linux:

```bash
cp .env.example .env
```

至少填写：

```dotenv
# 对话模型（Anthropic Messages API 兼容）
LLM_BASE_URL=https://api.anthropic.com
LLM_API_KEY=你的key
LLM_MODEL=claude-sonnet-4-5

# Embedding（OpenAI 兼容）
EMBEDDING_BASE_URL=https://api.openai.com/v1
EMBEDDING_API_KEY=你的key
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIM=1536

# 联网搜索（可选）
TAVILY_API_KEY=你的key

# 必填：浏览子代理模型的上下文窗口（token），按你实际使用的模型填写
BROWSER_CONTEXT_WINDOW=64000
# 子代理单次输出上限；Pydantic AI 默认 16384，复杂页面 + thinking 容易撞限
BROWSER_LLM_MAX_TOKENS=32768
# 子代理隐藏思考强度：off / low / medium / high
BROWSER_LLM_THINKING=low
```

**中文法律检索建议**：使用 bge-m3（1024 维）等中文 embedding，并把 `EMBEDDING_DIM=1024`。
**维度必须在首次建表前确定**；数据库里已有数据后再改维度会报错，需要重建 `legal_chunks` 表/索引，或删除 Docker volume 重新开始。

### 3. 启动数据库

```bash
docker compose up -d
docker compose ps
```

默认连接：`postgresql://lawagent:lawagent@127.0.0.1:5432/lawagent`。
首次启动会自动 `CREATE EXTENSION vector` 并建表；LangGraph checkpoint 表也会自动创建。

### 4. 启动后端

Windows（必须用这个入口，原因见“常见问题”）：

```bash
uv run python -m app.main
```

macOS/Linux / 通用：

```bash
uv run python -m app.main
# 或者：
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000 \
  --loop app.core.loop:selector_loop_factory
```

启动后会：

1. 连接数据库并创建 pgvector / checkpoint 表；
2. 加载 6 个技能、注册 10 个工具；
3. **打开一个可见 Chrome 窗口**（`browser_profile/` 持久化配置）；
4. 在 http://127.0.0.1:8000 提供服务。

检查：

```bash
curl http://127.0.0.1:8000/api/v1/health
```

打开 Swagger：http://127.0.0.1:8000/docs

### 5. 首次登录数据站点

- 国家法律法规数据库：通常无需登录。
- 人民法院案例库 / 中国裁判文书网：通常需要登录。

当 agent 访问需要登录的站点时，会通过 SSE `question` 事件提示。请在弹出的浏览器窗口里手动登录（不要让 agent 处理账号密码）。登录状态会保存在 `browser_profile/`，下次启动仍然有效。

## API 使用

### 发起对话（SSE）

```bash
curl -N -X POST http://127.0.0.1:8000/api/v1/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"message":"劳动合同到期不续签，有经济补偿吗？"}'
```

Windows Git Bash 直接传中文 JSON 可能出现编码问题，建议写入 UTF-8 文件：

```bash
curl -N -X POST http://127.0.0.1:8000/api/v1/chat/stream \
  -H "Content-Type: application/json; charset=utf-8" \
  --data-binary @request.json
```

返回事件示例（节选）：

```text
event: thread
data: {"thread_id": "9f2c...", "turn_id": "3a71..."}

event: tool_start
data: {"run_id":"...","name":"search_law_library","input":"..."}

event: tool_end
data: {"run_id":"...","name":"search_law_library","success":true,"duration_ms":420,"sources_added":6,"usage":{"component":"embedding","input_tokens":7,"output_tokens":0,"total_tokens":7,"requests":1,"estimated":true}}

event: thinking
data: {"content":"先确认合同形式，再判断效力。","segment":1}

event: token
data: {"content":"根据《劳动合同法》第四十六条","segment":1}

event: usage
data: {"thread_id":"9f2c...","turn_id":"3a71...","main_llm":{"input_tokens":10773,"output_tokens":236,"total_tokens":11009,"requests":2,"model":"...","estimated":false},"browser_llm":{...},"embedding":{...},"total":{"input_tokens":10780,"output_tokens":236,"total_tokens":11016,"requests":3},"embedding_estimated":true}

event: final
data: {"thread_id":"9f2c...","turn_id":"3a71...","message_id":"...","content":"... [1][2] ..."}

event: citations
data: {"sources":[{"index":1,"marker":"[1]","title":"《中华人民共和国劳动合同法》","article_number":"第四十六条","source_url":"https://flk.npc.gov.cn/...","status":"现行有效","fetched_at":"..."}]}

event: done
data: {"thread_id":"9f2c...","turn_id":"3a71...","interrupted":false,"finish_reason":"completed"}
```

`thinking` 是模型思考过程的增量，只实时推送，不进入 `final`、`citations`、历史或 checkpoint；前端建议放进可折叠面板，回答开始后自动收起。

### 回答 agent 的提问

当 agent 需要确认关键事实，或需要你登录站点时，会收到：

```text
event: question
data: {"interrupt_id":"...","kind":"ask_user","question":["合同是什么时候签订的？","有没有书面合同？"],"options":[["2025 年","2026 年"],["有","没有"]],"allow_free_text":true,"thread_id":"9f2c...","turn_id":"3a71..."}

event: usage
data: {"thread_id":"9f2c...","turn_id":"3a71...","main_llm":{...},"total":{...}}

event: done
data: {"thread_id":"9f2c...","turn_id":"3a71...","interrupted":true,"finish_reason":"interrupted"}
```

`question` 是问题数组，`options` 与之一一对应：`options[i]` 是第 i 个问题的选项，没有选项时为空数组。用同一个 `thread_id` 调用恢复接口；`answer` 可以是单个字符串，也可以按问题顺序传字符串数组：

```bash
curl -N -X POST http://127.0.0.1:8000/api/v1/chat/resume \
  -H "Content-Type: application/json" \
  -d '{"thread_id":"9f2c...","interrupt_id":"...","answer":["2026 年 1 月","有"]}'
```

按数组回答时，模型收到的工具结果会逐题标注：

```text
用户回答：
1. 合同是什么时候签订的？ → 2026 年 1 月
2. 有没有书面合同？ → 有
```

### 看子代理在做什么（实时）

agent 调用 `browse` 时，浏览器子代理要自己走很多步。这些步骤在它运行期间以 `browser_trace` 事件实时推过来，`run_id` 就是 `browse` 那次 `tool_start` / `tool_end` 的 `run_id`。下面是一次真实运行的输出（子代理的模型换成按脚本回答，内容略作删减）：

```text
event: tool_start
data: {"run_id":"01a2...","name":"browse","input":"{\"task\": \"读取当前页面地址\"}"}

event: browser_trace
data: {"run_id":"01a2...","seq":1,"type":"log","level":"INFO","t":0.02,"message":"Task: 读取当前页面地址 (workspace ...)"}

event: browser_trace
data: {"run_id":"01a2...","seq":3,"type":"log","level":"INFO","t":0.44,"step":2,"message":"step 2: print(cdp('Page.getFrameTree')['frameTree']['frame']['url'])"}

event: browser_trace
data: {"run_id":"01a2...","seq":4,"type":"log","level":"INFO","t":0.47,"step":3,"message":"step 3: 1/0 -> ZeroDivisionError: division by zero"}

event: browser_trace
data: {"run_id":"01a2...","seq":7,"type":"step","step":2,"t":0.44,"ok":true,"code":"print(cdp('Page.getFrameTree')['frameTree']['frame']['url'])","result":"about:blank\n","usage":{"input_tokens":56,"output_tokens":13,"total_tokens":69}}

event: browser_trace
data: {"run_id":"01a2...","seq":8,"type":"step","step":3,"t":0.47,"ok":false,"error":"ZeroDivisionError: division by zero","code":"1/0","result":"Error: Traceback (most recent call last): ...","usage":{...}}

event: browser_trace
data: {"run_id":"01a2...","seq":10,"type":"done","status":"completed","steps":4,"duration_s":0.36,"usage":{...},"error":null,"downloads":[],"trace_file":"browse_traces/browse_20261205_040440_b1e068a5.json"}

event: tool_end
data: {"run_id":"01a2...","name":"browse","success":true,...}
```

- `type=log`：运行中实时推来的一行 browser-use 日志。每执行一步一行，形如 `步骤号: 该步代码的首行 -> 报错`；重试、上下文压缩等是 `WARNING`。
- `type=step`：运行结束后补发，每次模型响应一条，带整段代码、REPL 返回内容、是否成功和这一步的 token。
- `type=done`：整次运行的结果，以及完整轨迹文件的路径。

这个分工是 browser-use 1.x 决定的：它取消了事件总线和步骤回调，运行期间对外只有日志可读，完整的代码和返回内容要等运行结束才拿得到。

SSE 里的代码和返回内容做了裁剪（2000 / 1500 字符），完整内容在 `trace_file` 指向的 JSON 里，路径相对 `agent_space/`。

### 其他接口

```bash
# 会话列表（按最近活动倒序；user_id 可选）
curl "http://127.0.0.1:8000/api/v1/chat/threads?limit=50&offset=0"

# 查看会话历史：assistant 消息带 sources 与 usage，刷新后引用和本轮用量都能还原
curl http://127.0.0.1:8000/api/v1/chat/threads/{thread_id}

# 删除会话
curl -X DELETE http://127.0.0.1:8000/api/v1/chat/threads/{thread_id}
```

会话列表示例（节选）：

```json
{
  "threads": [
    {
      "thread_id": "9f2c...",
      "user_id": "default",
      "title": "劳动合同到期不续签，有经济补偿吗？",
      "preview": "劳动合同期满终止，用人单位应当支付经济补偿。",
      "turns": 3,
      "pending": false,
      "created_at": "2026-12-05T10:00:00+08:00",
      "updated_at": "2026-12-05T12:00:00+08:00"
    }
  ],
  "total": 1,
  "limit": 50,
  "offset": 0
}
```

历史里的 `sources` 与 SSE `citations` 事件结构相同，`usage` 与 SSE `usage` 事件结构相同：

```json
{
  "role": "assistant",
  "content": "……[1][2]……",
  "sources": [
    {"index": 1, "marker": "[1]", "source_id": "S-1a2b3c4d", "title": "《中华人民共和国劳动合同法》", "source_url": "https://...", "quote": "……"}
  ],
  "usage": {
    "turn_id": "3a71...",
    "main_llm": {"input_tokens": 68648, "output_tokens": 6509, "total_tokens": 75157, "requests": 4},
    "browser_llm": {"total_tokens": 0, "requests": 0},
    "embedding": {"total_tokens": 338, "requests": 8, "estimated": true},
    "total": {"total_tokens": 75495, "requests": 12},
    "embedding_estimated": true
  }
}
```

`usage` 是整轮合计（包括 `ask_user` 中断前后），只挂在当轮最终回答上；没有 `final` 的轮次不返回 `usage`。升级前的历史用量没有消息关联，只计入 `/usage/*` 汇总。

完整 SSE 事件表见 [docs/architecture.md](docs/architecture.md)。

### 查询 token 用量

每轮对话的用量按三类记录到 PostgreSQL 表 `usage_events`，跨会话累计。也可以在每轮结束时直接读 SSE 的 `usage` 事件。

```bash
# 全局累计（所有会话）；days 可选，表示只看最近 N 天
curl "http://127.0.0.1:8000/api/v1/usage/summary?days=7"

# 某个会话的汇总 + 最近 50 轮明细
curl "http://127.0.0.1:8000/api/v1/usage/threads/{thread_id}?limit=50"
```

`summary` 返回示例（节选）：

```json
{
  "scope": "global",
  "days": 7,
  "total": {"input_tokens": 1234935, "output_tokens": 18939, "total_tokens": 1253874, "requests": 67, "cost_usd": null, "estimated": true},
  "by_component": {
    "main_llm":    {"total_tokens": 98828,   "requests": 10, "model": "deepseek-v4.1-flash", "estimated": false},
    "browser_llm": {"total_tokens": 1141460, "requests": 41, "model": "deepseek-v4.1-flash", "estimated": false},
    "embedding":   {"total_tokens": 13586,   "requests": 16, "model": "text-embedding-v4",   "estimated": true}
  },
  "by_model": ["按 组件 × 模型 的明细"]
}
```

读数时注意：

- `input_tokens` 是完整 prompt 大小，**已包含**缓存 token；`cache_read_tokens` / `cache_creation_tokens` 是它的子集，不要再加。
- 主模型和浏览器子代理是接口返回的精确值。embedding 接口不返回用量，一律是估算，`estimated: true`。
- 主模型接口不返回用量、或输出中途被取消时，主模型那一项也会是估算（同样 `estimated: true`）。
- `cost_usd` 目前只在 browser-use 认识模型价格时有值，否则为 `null`；主模型和 embedding 不计算费用。
- `browse` 是用量大头：实测一次 41 步的浏览任务约 114 万 token，占那一轮的 92%。

统计口径和实现细节见 [docs/architecture.md](docs/architecture.md) 第 10 节。

## 数据与引用流程

```
browse / fetch_url / web_search
        │
        ▼
agent_space/downloads/ 或页面文本
        │  ingest_material（官方 URL + 元数据）
        ▼
切块 → embedding → legal_documents / legal_chunks（pgvector）
        │  search_*_library（LangChain retriever tool）
        ▼
带 [S-xxxxxxxx] 的来源块 + artifact metadata
        │  模型在回答中引用
        ▼
服务端重编号 [1][2] → final + citations SSE
```

- `source_url` 是必填项；没有官方链接的数据不能入库。
- 同一 URL 重复入库：内容哈希相同 → 只刷新 `fetched_at`；内容变化 → 删除旧 chunk 并重建。
- 检索结果包含抓取时间与法律状态；系统提示要求过期或状态异常时重新抓取。
- 模型伪造不存在的来源标记会被替换为 `[来源未核]`，避免假引用。

## 配置说明

完整配置见 `.env.example`。常用项：

| 变量 | 说明 | 默认 |
|---|---|---|
| `LLM_PROVIDER` | 对话模型协议：anthropic / openai | anthropic |
| `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` | 对话模型 | Anthropic 官方 |
| `EMBEDDING_BASE_URL` / `EMBEDDING_API_KEY` / `EMBEDDING_MODEL` | Embedding | OpenAI text-embedding-3-small |
| `EMBEDDING_DIM` | 向量维度，必须与模型一致 | 1536 |
| `DATABASE_URL` | PostgreSQL 连接串 | 本机 lawagent |
| `TAVILY_API_KEY` | 联网搜索 | 空（不可用） |
| `BROWSER_HEADLESS` | 是否无头；登录场景必须 false | false |
| `BROWSER_USER_DATA_DIR` | 浏览器凭证目录 | browser_profile |
| `BROWSER_LLM_*` | 浏览子代理模型；留空复用 LLM_* | 复用 |
| `BROWSER_LLM_MAX_TOKENS` | 子代理单次输出上限（token），给 thinking + 工具调用留空间 | 32768 |
| `BROWSER_LLM_THINKING` | 子代理隐藏思考强度：off / low / medium / high | low |
| `BROWSER_CONTEXT_WINDOW` | **必填**：浏览子代理模型的上下文窗口（token），留空启动失败 | 无 |
| `AGENT_MAX_ITERATIONS` | 单轮工具循环上限 | 12 |
| `DATA_FRESHNESS_DAYS` | 来源时效提示阈值 | 180 |
| `RETRIEVER_TOP_K` | 每次检索返回数 | 6 |

## 测试

```bash
uv run pytest -q
uv run ruff check app
```

测试覆盖：

- 法规按“第X条”切块、案例递归切块、HTML 清洗
- 引用标记跨 chunk 重写、未知标记、全角标记、重复引用
- 路径穿越/URL 公网校验
- 记忆读写与越界拒绝
- 技能 frontmatter / 渐进式加载
- 假模型 + LangGraph：工具事件、`ask_user` 中断、resume、来源引用全链路
- token 用量：流式 usage 归一化（网关与官方两种上报形态）、中断/恢复同一 turn、出错与中途断流时的估算、落库行、查询接口
- 配置：`BROWSER_CONTEXT_WINDOW` 必填校验、传入子代理模型后 `context_window` 生效且不丢能力
- 浏览子代理轨迹：逐步记录的解析、日志钩子的安装与恢复、trace 事件实时穿过 browse 调用

默认测试不启动浏览器，也不调用任何模型。下面这条会启动真实 Chromium、走完整个 `browse` 链路，子代理的模型按脚本回答，不花 token：

```bash
LAWAGENT_BROWSER_TEST=1 uv run pytest -q app/test/test_browser_trace_live.py
```

## 常见问题

### Windows 报 `Psycopg cannot use the 'ProactorEventLoop'`

psycopg 异步驱动不支持 Windows 默认事件循环。请用：

```bash
uv run python -m app.main
```

`app/main.py` 已内置 `--loop app.core.loop:selector_loop_factory`。如果直接用 uvicorn CLI，必须加该参数。

为什么需要双事件循环：browser-use 1.x 需要 ProactorEventLoop（启动 REPL 子进程），psycopg 异步驱动需要 SelectorEventLoop。项目让 FastAPI/数据库跑在 Selector 主循环，浏览器单独跑在 `lawagent-browser` 线程的 Proactor 循环中；你不需要手动处理，正常启动即可。

### 检索/入库报 404 或 403（embedding）

检索工具第一步是调用 embedding，把 query 转成向量；入库也要先 embedding。因此 embedding 接口报错会同时影响 `search_*_library` 和 `ingest_material`。

- **404**：`EMBEDDING_BASE_URL` 路径不对。`OpenAIEmbeddings` 会在 base URL 后追加 `/embeddings`，所以 base URL 应填服务商的 OpenAI 兼容 API 根路径（通常以 `/v1` 结尾），不要写成 `/api/v1`，也不要包含 `/embeddings`。
  例如通义千问兼容模式应填：
  `https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1`
- **403 `insufficient_quota`**：路径对了，但账号的 embedding 免费额度已用完，或开启了“仅使用免费额度”。在服务商控制台充值/关闭该模式，或换一个 embedding 服务商。
- **401/403 鉴权**：检查 `EMBEDDING_API_KEY` 是否属于该 base URL 对应的服务商。
- 修改后重启应用；如果换了输出维度不同的模型，需要重建向量表或重置 Docker volume。

健康检查会显示当前 `models.embedding_base_url`、`embedding_model`、`embedding_dim`，可先核对。

### Chrome profile 被占用

确认没有其他 Chrome 正在使用 `browser_profile/`。不要在 Chrome 未退出时删除 `lockfile`；先关闭对应进程，再重启应用。应用正常关闭时会自动释放。

### 修改 `EMBEDDING_DIM` 后启动失败

数据库列已按旧维度建表。需要：

- 首次使用前确定维度；或
- 迁移 `legal_chunks.embedding` 列并重建 HNSW 索引；或
- 删除 volume 重新开始：`docker compose down -v`（会删除所有已入库数据和 checkpoint，谨慎）。

### 模型返回 403 / 401

检查 `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL` 是否匹配。健康检查会显示 `llm_configured`，但不验证 key 是否有效。

### 检索不到内容

知识库初始为空，需要 agent 先通过 `browse`/`fetch_url` 获取并 `ingest_material` 入库。也可以让 agent 直接检索在线站点。健康检查的 `database.data` 会显示文档/切块数量。

### 浏览器站点改版

站点技能和浏览 prompt 可能需要更新。查看 `app/agent/skills/*/SKILL.md` 中的 URL/步骤；工具会返回 `SITE_CHANGED`，不会编造页面内容。

### 浏览子代理报 `Model token limit ... before any response was generated`

这是**输出预算**被隐藏思考用完，不是输入上下文超限，和 `BROWSER_CONTEXT_WINDOW`、`LLM_MAX_TOKENS` 无关。

- 调大 `BROWSER_LLM_MAX_TOKENS`（默认 32768）；
- 降低 `BROWSER_LLM_THINKING`（`low` 或 `off`）；
- 如果网关不支持 thinking 参数，用 `off` 或换一个非 thinking 的 `BROWSER_LLM_MODEL`。

这个错误不会影响主模型；子代理有独立的模型配置。

## 安全与边界

- 本项目面向个人本地使用。**不要直接暴露到公网**；没有用户认证，`fetch_url` 只做公网地址校验（任意域名可访问），SSRF 防护不覆盖域名层面。
- 浏览器可以访问公网任意地址；请只让 agent 处理你信任的咨询任务。
- 默认设置 `ANONYMIZED_TELEMETRY=false`，关闭 browser-use 的匿名遥测；如要开启，启动前自行设置该环境变量。
- 登录凭证只保存在本地 `browser_profile/`，不要提交到 Git（已在 `.gitignore`）。
- `agent_space/` 可能包含案件材料和记忆，开源/分享前请清理。
- 法律信息不构成正式法律意见；重大事项请委托当地执业律师。

## License

MIT，见 [LICENSE](LICENSE)。