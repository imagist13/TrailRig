# TrailRig（轨迹台）

TrailRig 是一个面向 LLM Agent 的 **Harness-first 强化学习框架**。

它不重写 Agent：外部 Harness（Pi、Claude Code、Codex、任意支持标准模型协议的
Agent）原样运行，TrailRig 通过本地 ModelGateway 代理并记录每一次模型调用，
把真实 token trace、工具调用和验证反馈转化为可训练的 GRPO 轨迹。

- 版本：`0.4.3`
- Python：`>= 3.11`
- 许可证：MIT

## 设计约束

1. 模型生成与工具执行分离：Harness 只通过 HTTP 与 Gateway 交互。
2. 只对模型生成的 token 计算策略损失；prompt 和 tool observation 的 advantage 为 0。
3. 外部 Harness 零改动：只要求一种模型协议（OpenAI Chat Completions、
   Anthropic Messages 或 OpenAI Responses），不需要导入 TrailRig。
4. 基础设施失败（超时、非零退出、缺少结果文件）与模型失败严格隔离，前者不进入训练。
5. 任务、模型、Harness、奖励和代码版本都可追踪（provenance）。
6. 训练后端可替换：PyTRIO 是真实后端，`DryRunOptimizer` 用于离线验证批次。

## 架构总览

下图是主架构（外部 Harness 路径）；本地闭环与分布式共用其中的契约和训练组件，
只是数据来源不同。

![TrailRig 架构总览：任务 → Harness → ModelGateway → 轨迹 → Reward → GRPO → LoRA](docs/assets/architecture.svg)

<details>
<summary>纯文本版架构图</summary>

```text
tasks/*.json ──► TaskSource ──► ExternalHarnessEngine
                                     │
                                     ▼
                          LocalHarnessRunner ──► Harness 子进程
                                     │                │
                      workspace / env 白名单         │ OPENAI_BASE_URL
                                     │                ▼
                                     │        ModelGateway（Chat / Anthropic / Responses）
                                     │          ├─ PyTriOSamplingBackend → PyTRIO
                                     │          └─ ScriptedCounterBackend（离线）
                                     │                │
                                     │        GatewayExchange[]（真实 token/logprob）
                                     ▼                ▼
                              Reward 评分 ──► HarnessRun
                                     │
                                     ▼
                          HarnessGRPOTrainer（组内优势 / loss mask）
                                     │
                                     ▼
                          PyTRIOOptimizer → LoRA checkpoint
```

</details>

三种运行形态：

| 形态 | 入口 | 模型后端 | 依赖 |
|---|---|---|---|
| 本地闭环 | `eval` / `train` | `ScriptedCounterActor` | 无（纯标准库） |
| 外部 Harness | `external-eval` / `external-train` | PyTRIO 或 scripted | Pi/Node、PyTRIO（可选） |
| 分布式 | `serve` + `worker` / `distributed-smoke` | PyTRIO | FastAPI、uvicorn、PyTRIO |

## 核心契约

核心稳定结构定义在 `contracts.py`、`external/contracts.py` 和
`control/models.py`：

| 契约 | 说明 |
|---|---|
| `Task` / `Prompt` / `Completion` | 任务、消息序列和一次生成结果（含 token IDs 与 logprobs） |
| `Turn` / `Episode` | 一次 actor-action-harness 循环；一组 Turn 及其奖励 |
| `ToolResult` / `Observation` | 工具执行结果与环境观察 |
| `GatewayExchange` | Gateway 捕获的一次请求/响应，含 messages、tools、token trace、latency |
| `HarnessRun` | 一次外部 Harness 运行：workspace、stdout/stderr、result、exchanges、错误分类 |
| `TokenTrainingExample` / `TrainingBatch` | GRPO 训练样本：`sequence_ids`、`old_logprobs`、`loss_mask`、`advantage` |
| `EpisodeJob` | Control Plane 队列中的单个 episode 任务 |

GRPO 计算规则（`trainers/grpo.py`）：

```text
advantage   = (reward - group_mean) / (group_std + epsilon)
sequence    = prompt_tokens + response_tokens
old_logprobs = 0 * len(prompt) + response_logprobs
loss_mask   = 0 * len(prompt) + 1 * len(response)
```

同组奖励方差为 0 时 advantage 置 0，不发送空更新。

## 模块地图

```text
src/trailrig/
├── contracts.py          # Task / Episode / Turn / Completion 等核心数据契约
├── tasks.py              # JsonTaskSource（支持 split 元数据）
├── config.py             # 本地闭环 JSON 配置
├── errors.py             # 异常层级
├── storage.py            # RunStore：run 目录、JSONL、episode、训练产物
├── provenance.py         # Git/Python/平台/task 哈希等可复现信息
├── cli.py                # 所有命令行入口
├── harness/              # Harness 协议、工具注册表、CounterHarness
├── actors/               # Actor 协议、JSON action 解析、ScriptedCounterActor
├── rollouts/             # RolloutEngine：Agent loop 与分组采集
├── rewards/              # 本地 Reward 协议与 CounterReward
├── trainers/             # GRPO 批次准备、PolicyOptimizer、DryRunOptimizer
├── gateway/              # ModelGateway、OpenAI 契约、采样/脚本后端
├── external/             # Harness 子进程、外部配置、奖励、GRPO 训练器
├── integrations/         # Pi 模型配置、PyTRIOActor、PyTRIOOptimizer
├── control/              # FastAPI 控制面、SQLite 队列、Worker、distributed-smoke
└── tracking/             # MetricsSink、JSONL 与 SwanLab 后端
```

## 安装与快速开始

```powershell
python -m pip install -e ".[dev]"                        # 核心 + 测试工具
python -m pip install -e ".[pytrio,server,tracking,dev]" # 真实训练 / 控制面 / 追踪
```

可选外部组件：

- Pi 1.5.2：`.\scripts\install_pi.ps1`（需要 Node.js >= 22.19，安装在 `.tools/pi`）
- Docker：用于 `pi_sandbox.json` 的容器运行和 HumanEval grader
- PyTRIO：隔离安装与登录见 [docs/pytrio.md](docs/pytrio.md)

最小验证：

```powershell
python -m trailrig eval --config configs/mini_tool.json
python -m trailrig external-eval --config configs/external_counter.json  # 无模型依赖
python -m trailrig pytrio-doctor --connect                               # 需要 PyTRIO
```

## 运行形态

### 1. 本地闭环

不依赖网络和外部模型，用脚本 Actor 和 CounterHarness 验证整条数据链路：

```powershell
python -m trailrig eval --config configs/mini_tool.json
python -m trailrig train --config configs/mini_tool.json
python -m trailrig replay runs/<run-id>/episodes/<episode-id>.json
```

`eval` 按任务采集多组 episode；`train` 构造 GRPO 批次并用 `DryRunOptimizer`
验证 token、loss mask 和优势，**不更新权重**。`configs/mixed_counter.json`
会注入可控失败样本，产生非零的组内优势信号。

### 2. 外部 Harness + Gateway

这是主架构：Harness 作为独立子进程运行，只看到标准模型协议（Chat
Completions / Anthropic Messages / OpenAI Responses）。

- 每次运行创建独立 `workspace`，任务中的隐藏字段（如 `verification`）会被移除。
- 子进程只继承白名单环境变量，不会泄露 `PYTRIO_API_KEY`、`HF_TOKEN` 等密钥。
- Gateway 提供三种模型协议：`POST /v1/chat/completions`、
  `POST /v1/messages`（Anthropic，Claude Code）、`POST /v1/responses`
  （OpenAI Responses，Codex），以及 `GET /v1/models`、`GET /health`。
  通过 `Authorization: Bearer` 或 `x-api-key` 校验；`X-TrailRig-Session-ID`
  关联轨迹，已经开始的 session id 也可直接作为 API Key（用于无法自定义
  请求头的 Harness）。
- 每个 session 同时注入 `OPENAI_*` 与 `ANTHROPIC_*` 环境变量，Harness 无需
  额外配置即可选择任一协议。
- 支持 `harness.container_image`，以 Docker 运行
  （`--rm --init --pids-limit 256 --memory 2g --cpus 2`，只挂载当前 workspace）。
  协议转换细节见 [docs/protocols.md](docs/protocols.md)。

奖励类型：

| `reward.kind` | 判定方式 |
|---|---|
| `counter` | 校验 Harness 结果文件中的答案 |
| `files` | 校验 workspace 中的 `expected_files`（PiArtifactReward） |
| `humaneval` | Docker 内运行隐藏测试，禁网、非 root |
| `host_humaneval` | 宿主子进程运行隐藏测试：`python -I`、AST import 白名单、受限 builtin、超时 |

基础设施失败统一返回 `infrastructure = -1.0`，保留用于诊断但不参与训练。

训练时 `HarnessGRPOTrainer` 会：

1. 过滤不可训练运行；
2. 按 `group_id` 做奖励归一化；
3. 若同一运行内多次模型调用的 prompt token 前缀严格连续，则拼接为
   `continuous_episode`，否则安全回退为 per-model-call 样本；
4. 交给 `PyTRIOOptimizer`，构造右移的 `importance_sampling` Datum
   （`input=sequence[:-1]`、`target=sequence[1:]`），调用
   `forward_backward + optim_step`，保存 LoRA sampler weights。

```powershell
python -m trailrig external-eval --config configs/external_counter.json
python -m trailrig external-eval --config configs/pi_smoke.json
python -m trailrig external-train --config configs/pi_train_mixed.json
python -m trailrig external-eval --config configs/pi_split_experiment.json --split dev --model-path "trio://..."
```

Pi 1.5.2 的接入方式见 [docs/pi.md](docs/pi.md)：每次运行生成隔离的
`models.json`，Pi 以 headless 模式通过 Gateway 请求当前训练模型；
Qwen 原生 `<tool_call>` 文本会被转换为 OpenAI `tool_calls` 再返回给 Pi。

Claude Code 与 Codex 可以按各自原生协议接入：分别读取
`ANTHROPIC_BASE_URL` / `ANTHROPIC_API_KEY` 和 `OPENAI_BASE_URL` /
`OPENAI_API_KEY`，由 Gateway 把 Anthropic Messages / Responses 请求统一为
同一条训练轨迹。转换规则、SSE 事件和手动接入示例见
[docs/protocols.md](docs/protocols.md)。

接入自己的 Harness 只需要遵守最小协议（参考
[examples/external_counter_harness.py](examples/external_counter_harness.py)）：

1. 从 `TRAILRIG_TASK_INSTRUCTION` / `TRAILRIG_TASK_JSON` 读取任务；
2. 用 `OPENAI_BASE_URL` + `OPENAI_API_KEY` 等 Harness 原生配置请求 Gateway
   （三种协议任选），需要显式关联轨迹时带上 `X-TrailRig-Session-ID`；
3. 把最终结果写入 `TRAILRIG_RESULT_FILE`，交给 Reward 校验。

### 3. 分布式 Control Plane

`control/` 把实验编译为 episode 队列，由多个 pull-based Worker 并发执行：

```text
pending ──claim──► running(worker_id, lease_until) ──► completed / failed
                      │
                      └─ 租约过期 → 自动回到 pending
```

- SQLite（WAL 模式）保存 Worker 和 Episode 状态。
- Worker 受容量和租约约束；只有租约持有者能提交完成。
- Control Plane API：`/v1/workers/*`、`/v1/experiments/{id}/submit`、
  `/v1/episodes/claim`、`/v1/episodes/{id}/complete`、
  `GET /v1/episodes/{id}`、`GET /v1/experiments/{id}`。

```powershell
python -m trailrig serve --store runs/control.sqlite3 --port 8765
python -m trailrig worker --coordinator http://127.0.0.1:8765 `
  --config configs/pi_sandbox.json --worker-id worker-1 --capacity 1
python -m trailrig distributed-smoke --config configs/pi_sandbox.json --workers 2
```

`distributed-smoke` 自动完成：启动控制面 → 启动 N 个 Worker → 提交
“任务 × group_size” 个 Episode → 等待全部完成 → 重建 `HarnessRun` →
GRPO 过滤 → PyTRIO 更新 → 保存 checkpoint → 写 `distributed/summary.json`。

## 配置

内置任务集在 `tasks/`，对应配置在 `configs/`，两者通过 `task_file` 关联。

本地闭环配置（`configs/mini_tool.json` 节选）：

```json
{
  "task_file": "../tasks/mini_tool.json",
  "output_dir": "../runs",
  "group_size": 2,
  "max_steps": 4,
  "actor": {"kind": "scripted_counter"},
  "reward": {"kind": "counter"},
  "training": {"algorithm": "grpo", "normalize_std": true, "advantage_epsilon": 1e-06}
}
```

外部 Harness 配置（`configs/pi_split_experiment.json` 的字段结构）：

| 字段 | 说明 |
|---|---|
| `task_file` / `output_dir` / `run_name` | 任务文件、输出目录、运行名（相对路径相对配置文件解析） |
| `group_size` | 每个任务的采样次数，同一 `group_id` 内计算优势 |
| `task_split` / `max_tasks` | 按 `metadata.split` 筛选，限制任务数量 |
| `backend` | `kind`（`pytrio` / `scripted_counter`）、`model`、`enable_thinking` |
| `harness` | `name`、`command`、`result_file`、`timeout_seconds`、`env`、可选 `container_image` |
| `reward` | `kind`（`counter` / `files` / `humaneval` / `host_humaneval`）及超时 |
| `training` | `algorithm`、`optimizer`、`normalize_std`、`advantage_epsilon`、`learning_rate`、`rank`、`seed`、`steps`、`save_every`、`max_examples`、`max_sequence_tokens` |
| `tracking` | `kind`、`project`、`mode`、`tags`、`group`、`log_dir`、`fail_open` |

## CLI

| 命令 | 作用 |
|---|---|
| `eval` / `train` | 本地闭环采集 / GRPO 批次验证（dry-run） |
| `replay` | 回放单个 episode |
| `pytrio-doctor` / `pytrio-smoke` | 检查 PyTRIO SDK、凭据与最小推理 |
| `pytrio-counter-rl` | Counter 任务上的真实 PyTRIO GRPO 更新 |
| `external-eval` / `external-train` | 外部 Harness 评测 / 多步真实训练 |
| `serve` / `worker` | 启动 Control Plane / pull-based Worker |
| `distributed-smoke` | 一键多 Worker 端到端实验 |

## 运行产物

```text
runs/<run-id>/
├── config.json
├── provenance.json          # trailrig/python/platform/git/task 哈希
├── metrics.jsonl            # 始终写入的权威指标
├── swanlog/                 # SwanLab local 模式
├── episodes.jsonl           # 本地闭环
├── episodes/<id>.json
├── summary.json
├── training/                # 本地闭环批次
│   ├── batch.json
│   ├── examples.jsonl
│   └── summary.json
├── harness_runs.jsonl       # external-eval / external-train
├── harness_runs/<id>.json   # 单次 HarnessRun 完整记录
├── steps/0001/              # 多步 external-train
├── distributed/             # distributed-smoke
│   ├── harness_runs.jsonl
│   └── summary.json
├── workers/worker-N.log     # Worker 进程日志
└── control.sqlite3          # 控制面状态
```

## 实验追踪

SwanLab 是可选观测后端，安装：

```powershell
python -m pip install -e ".[tracking]"
```

- `local`（默认）：无需账号，写入 `runs/<run-id>/swanlog/`，可用 `swanlab watch` 查看。
- `offline`：稍后执行 `swanlab sync`。
- `online`：同步云端，需要登录或凭据。
- `disabled`：只保留 `metrics.jsonl`。

`JsonlMetricsSink` 始终写入，是实验状态的权威来源；SwanLab 初始化或记录失败
不会中断训练（`fail_open=true`）。指标命名空间包括 `rollout/*`、`eval/*`、
`train/*`、`scheduler/*`、`reward/*`、`run/*`。详见 [docs/swanlab.md](docs/swanlab.md)。

## 已验证结果

- Pi 1.5.2 + Qwen/Qwen3.5-4B 校准集（3 任务 × 4 轨迹）baseline 成功率 83.3%，
  完成真实 PyTRIO LoRA 更新与 adapter 加载；单步结果不足以证明能力提升。
- HumanEval pilot（12 任务）：test split base 8/12 → adapter 10/12；
  `make_palindrome` 3/8 → 5/8；合并 held-out 23/28 → 25/28。
- 已跑通 2 Worker 的 Docker/Pi/PyTRIO 真实闭环并产出 LoRA checkpoint；
  4 Worker 调度也验证过 64 个 Episode 全部完成（89.1% 成功率）。

详细记录见 [docs/experiments/humaneval-pilot.md](docs/experiments/humaneval-pilot.md)
与 [docs/v0.4-unified-slice.md](docs/v0.4-unified-slice.md)。

## 开发与测试

```powershell
python -m pytest
ruff check .
ruff format --check .
```

CI 在 Python 3.11/3.12/3.13 上执行 `ruff check`、`ruff format --check` 和
`pytest`。测试覆盖 Agent loop、GRPO 优势与掩码、Gateway/Harness 故障隔离、
Docker 命令构造、PyTRIO Datum 对齐、Control Plane 租约语义、HumanEval 评分器、
SwanLab 故障降级和 provenance。

实验与辅助脚本在 `scripts/`：HumanEval 任务生成、多 seed 统计评测、
SwanLab 本地对比看板和 Pi 安装。示例 Harness 在 `examples/`
（Counter、Pi 的 Python/Node 版本）。

## 当前限制

- Harness 与评分器是进程隔离而非强安全沙箱；`host_humaneval` 依赖 AST 白名单、
  受限 builtin 和超时，不等同于容器。
- Pi 目前验证 `read/write/ls`，尚未开放 shell 和代码编辑任务。
- Gateway 实现 `chat/completions`、Anthropic Messages 与 OpenAI Responses
  三个前端；流式响应都由完整生成结果模拟为 SSE，不是逐 token 增量。
- 协议转换覆盖 coding agent 常用子集：图片、reasoning 和托管工具 item
  不会进入训练文本。转换逻辑和 SSE 事件形状有请求级测试，但真实
  Claude Code / Codex 二进制的端到端回归尚未进入 CI。
- 上下文重写或 prompt token 前缀不连续时，训练样本会回退为 per-model-call。
- Control Plane 是本地单控制面 + SQLite，尚未实现跨机器队列和学习价值调度。
- 真实训练后端目前只有 PyTRIO；TRL/Slime bridge 尚未接入。

## 文档

| 文档 | 内容 |
|---|---|
| [docs/architecture.md](docs/architecture.md) | 核心模块、Agent loop、轨迹与训练契约 |
| [docs/v0.2-architecture.md](docs/v0.2-architecture.md) | 外部 Harness、Gateway 与失败隔离 |
| [docs/v0.3-experiment.md](docs/v0.3-experiment.md) | split、provenance、多步训练与 checkpoint 评测 |
| [docs/v0.4-unified-slice.md](docs/v0.4-unified-slice.md) | Control Plane、Worker、Docker 统一垂直切片 |
| [docs/protocols.md](docs/protocols.md) | Chat / Anthropic Messages / Responses 协议转换与接入 |
| [docs/pi.md](docs/pi.md) | Pi 1.5.2 固定版本安装与接入 |
| [docs/pytrio.md](docs/pytrio.md) | PyTRIO 隔离安装、登录与验证标准 |
| [docs/swanlab.md](docs/swanlab.md) | SwanLab 模式、指标与故障隔离 |
| [docs/experiments/humaneval-pilot.md](docs/experiments/humaneval-pilot.md) | HumanEval adapter pilot 与 held-out 结果 |
