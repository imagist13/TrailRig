# Harness 协议接入

## 目标

不同 Agent Harness 使用不同的模型协议。TrailRig 的 ModelGateway 在原生的
`chat/completions` 之外，直接实现 Anthropic Messages 和 OpenAI Responses
两个前端，把入站请求转换成内部的 `ChatCompletionRequest`，再把采样结果
渲染回对应协议。Harness 无需导入 TrailRig，也无需 Shim 进程。

```text
Claude Code ── /v1/messages ──┐
Codex       ── /v1/responses ─┼─► 协议转换 ──► ChatCompletionRequest
Pi / 自定义 ── /v1/chat/completions ─┘              │
                                                   ▼
                                        backend.complete → PyTRIO
                                                   │
                     GatewayExchange（统一轨迹）◄──┘
```

无论入站协议是什么，`GatewayExchange.request` 都保存转换后的
`ChatCompletionRequest`，因此 GRPO 训练、前缀拼接和故障隔离逻辑完全共用。

## 端点

| 协议 | 端点 | 认证头 | 典型 Harness |
|---|---|---|---|
| OpenAI Chat Completions | `POST /v1/chat/completions` | `Authorization: Bearer <token>` | Pi、自定义 Harness |
| Anthropic Messages | `POST /v1/messages` | `x-api-key: <token>` | Claude Code |
| OpenAI Responses | `POST /v1/responses` | `Authorization: Bearer <token>` | Codex |

`GET /v1/models` 和 `GET /health` 与之前一致。

## 认证与会话

- 默认 token 是 `ModelGateway(access_token=...)`，本地默认 `trailrig-local`。
- 用默认 token 时，`X-TrailRig-Session-ID` 请求头决定轨迹归属，缺省为 `default`。
- 已经 `begin_session()` 的 session id 也可以直接当作 API Key 使用。
  Claude Code 无法自定义请求头，`LocalHarnessRunner` 因此把
  `ANTHROPIC_API_KEY` 设为当前 session id。
- 未知凭据返回 401；错误体按对应协议渲染。

## 请求转换

Anthropic Messages：

- `system`（字符串或 text block 列表）→ `system` 消息；Claude Code 每次请求
  变化的 `x-anthropic-billing-header` 会被剥离（原始请求仍保留在 `raw`）。
- assistant 的 `text` / `tool_use` block → `content` + OpenAI `tool_calls`。
- user 的 `tool_result` block → `tool` 消息（`is_error` 前缀 `[Tool Error]`）；
  同一条 user 消息里随行的 text 保留为一条尾随 user 消息。
- `tools[].input_schema` → `function.parameters`。
- `max_tokens`、`temperature`、`top_p`、`stop_sequences` → `SamplingParams`。

OpenAI Responses：

- `instructions` → `system` 消息。
- `input` 可以是字符串或 item 列表：`message`（`input_text` / `output_text`
  content）、`function_call`、`function_call_output` 分别映射到
  user/assistant、assistant `tool_calls`、`tool` 消息。
- 同属一轮的连续 assistant item 会合并为一条 assistant 消息。
- `reasoning` 和托管工具 item 没有 chat 模板等价物，直接丢弃。
- 扁平 `function` 工具定义 → OpenAI 嵌套 `function` 结构；
  `max_output_tokens` → `SamplingParams.max_tokens`。

## 响应转换

- Anthropic：返回 `message` 对象，正文为 `text` / `tool_use` content block，
  `stop_reason` 取 `tool_use`、`max_tokens` 或 `end_turn`。
- Responses：返回 `response` 对象，`output` 为 `message` 和 `function_call`
  item，`usage` 包含 input/output/total tokens。
- 流式请求按协议发送 SSE：Anthropic 的 `message_start` → `content_block_*`
  → `message_delta` → `message_stop`；Responses 的 `response.created` →
  `response.output_item.*` → `response.completed`。
- 与 chat 端点一致，模型产生 tool call 时不再暴露包含 `<tool_call>` 标记的
  原始文本。

## 环境变量

`LocalHarnessRunner` 为每个 session 注入：

| 变量 | 值 |
|---|---|
| `OPENAI_BASE_URL` / `OPENAI_API_KEY` | Gateway `/v1` 地址 / access token |
| `ANTHROPIC_BASE_URL` | Gateway 源地址（不含 `/v1`，客户端自行追加 `/v1/messages`） |
| `ANTHROPIC_API_KEY` | 当前 session id |
| `ANTHROPIC_MODEL` | 配置中的模型名 |
| `TRAILRIG_SESSION_ID` | 当前 session id |

Docker 运行时，两个 base URL 都会改写为 `host.docker.internal`，容器环境变量
白名单放行 `TRAILRIG_`、`OPENAI_`、`ANTHROPIC_` 前缀。

## 手动接入

Claude Code：

```powershell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:<port>"
$env:ANTHROPIC_API_KEY = "<已 begin_session 的 session id>"
claude -p "Fix the failing test." --output-format stream-json --verbose
```

Codex 使用 custom provider，配置 `wire_api = "responses"`、`base_url` 指向
Gateway 的 `/v1`，`env_key` 指向一个值为 access token 或 session id 的环境变量
（Codex 不能发送 `X-TrailRig-Session-ID` 时，用 session id 作为 key）。

由 `external-eval` / `external-train` / `worker` 启动的 Harness 会自动获得上述
环境变量，不需要手动设置。

仓库测试覆盖请求转换、响应渲染和 SSE 事件序列。Claude Code 2.1.248 与
Codex 0.146.1 已通过本地确定性 Gateway 的真实二进制冒烟；该检查需要本机
安装 CLI，因此尚未进入 CI。

## 限制

- 流式响应仍由一次完整采样结果回放为 SSE，不是逐 token 增量。
- 图片、reasoning 内容和 prompt caching 字段不会进入训练文本。
- 协议转换只覆盖 coding agent 常用的子集，未实现的字段保留在
  `request.raw` 中供诊断。
