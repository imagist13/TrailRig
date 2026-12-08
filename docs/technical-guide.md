# TrailRig 技术指南

> 面向实现、集成和实验运维。项目定位与快速开始请先看仓库根目录
> [README](../README.md)。

## 1. 设计约束

1. **Harness 原样运行**：只要求 Harness 支持 OpenAI Chat Completions、
   Anthropic Messages 或 OpenAI Responses 之一，不导入 TrailRig SDK。
2. **模型与工具执行分离**：Harness 通过 HTTP 与 ModelGateway 交互；工具由
   Harness 自身执行。
3. **只训练模型响应**：prompt 与 tool observation 的 advantage 和 loss mask
   都为 0，策略损失只覆盖模型生成 token。
4. **失败隔离**：运行时、超时、挂载、评测器等基础设施失败记为
   `infrastructure = -1.0`，不进入训练。达到模型 turn 上限且已有真实 token
   trace 的 rollout 仍可评分和训练。
5. **可追溯**：任务、模型、Harness、代码版本、配置哈希、token trace、奖励和
   checkpoint 都写入 run provenance。

详细架构见 [architecture.md](architecture.md) 与
[v0.2-architecture.md](v0.2-architecture.md)。

## 2. 执行链

```text
TaskSource
  -> Orchestrator / static shards
  -> Harness sandbox
  -> ModelGateway
  -> PyTRIO sampler
  -> Harness artifacts
  -> Reward
  -> HarnessRun
  -> HarnessGRPOTrainer
  -> PyTRIO optimizer
  -> LoRA checkpoint
```

三种执行路径：

| 路径 | 入口 | 运行环境 | 模型 |
|---|---|---|---|
| 本地闭环 | `eval` / `train` | 当前进程 | ScriptedCounterActor |
| 外部 Harness | `external-eval` / `external-train` | Harness 子进程 | PyTRIO 或 scripted |
| Go 静态分片 | `agent` + `go-distributed` | Linux namespaces + cgroup v2 | PyTRIO 或 scripted |

Go 路径使用 `fnv1a(task_id) % shard_count` 固定分片；同一 task 的所有 sample
落在同一 shard。多个 worker 共享 bridge/IPAM runtime state，但 workspace 和
日志按 shard/episode 隔离。

## 3. ModelGateway

Gateway 对 Harness 暴露：

- `POST /v1/chat/completions`
- `POST /v1/messages`
- `POST /v1/responses`
- `GET /v1/models`
- `GET /health`

认证支持 `Authorization: Bearer`、`x-api-key`，以及已开始 session id 直接作为
API Key。请求通过 `X-TrailRig-Session-ID` 或 session credential 关联轨迹。

每次 exchange 保存 messages、tools、token ids、logprobs、finish reason、
usage、latency 和原始协议请求。协议转换与 SSE 细节见
[protocols.md](protocols.md)。

## 4. 轨迹与训练

GRPO 按 `group_id` 归一化奖励：

```text
advantage = (reward - group_mean) / (group_std + epsilon)
```

同组方差为 0 时不发送空更新。训练样本包含：

- `sequence_ids`
- `old_logprobs`
- `loss_mask`
- `advantage`
- `group_id`、task 与 run metadata

若同一 Harness run 的模型请求保持严格 token 前缀，训练器生成
`continuous_episode`；否则回退为 `per_model_call`。tokenizer 词表外样本会被
过滤并记录数量。

PyTRIO optimizer 使用右移 importance-sampling Datum：

```text
input       = sequence[:-1]
target      = sequence[1:]
loss_mask   = mask[1:]
```

训练步骤通过 `save_weights_for_sampler` 保存 LoRA，并可在下一轮实验前热切换
sidecar sampler。PyTRIO 安装与验证见 [pytrio.md](pytrio.md)。

## 5. 奖励与沙箱

| `reward.kind` | 行为 |
|---|---|
| `counter` | 校验结果 JSON |
| `files` | 校验 workspace 中的 expected files |
| `humaneval` | Docker 内运行隐藏测试 |
| `host_humaneval` | 宿主受限子进程运行隐藏测试 |
| `sandbox_humaneval` | Go 沙箱内运行 HumanEval，workspace 只读、禁网 |
| `sandbox_pytest` | Go 沙箱内运行任意隐藏 pytest，支持部分通过奖励 |

Go runtime 提供：

- overlayfs 每 session 可写文件系统
- PID/UTS/IPC/mount namespaces
- cgroup v2 memory/pids/cpu 限额
- `host`、`none`、`bridge` 网络
- init/reaper、超时回收与 session GC
- `bridge` IPAM、Gateway DNAT、DNS、NAT 与 session 隔离

完整运行时、权限、网络和清理规则见 [go-runtime.md](go-runtime.md)。

## 6. Harness recipe

`harness.recipe` 支持：

| recipe | 接入 |
|---|---|
| `pi` | Pi 1.5.2，项目级 Agent Skills |
| `claude_code` | Anthropic Messages，隔离 `CLAUDE_CONFIG_DIR` |
| `codex` | OpenAI Responses，隔离 `CODEX_HOME` |

recipe 只负责 CLI 定位、只读工具链挂载、环境变量与按 session 配置。任务指令、
结果文件和奖励仍由外部配置决定。Pi 接入见 [pi.md](pi.md)。

## 7. 配置

外部 Harness 配置的核心字段：

| 字段 | 说明 |
|---|---|
| `task_file` | 任务 JSON |
| `output_dir` / `run_name` | run 输出目录与名称 |
| `group_size` | 每 task 采样数 |
| `task_split` / `max_tasks` | 数据集筛选 |
| `backend` | `pytrio` 或 `scripted_counter` |
| `harness` | command、timeout、env、image、recipe |
| `reward` | reward kind 与限额 |
| `training` | GRPO/LoRA 参数、steps、save cadence、batch 上限 |
| `tracking` | JSONL 之外的 SwanLab 配置 |

模板位于 `configs/`。实验协议应冻结 task/config 哈希，避免运行后修改导致不可比。

## 8. CLI

| 命令 | 作用 |
|---|---|
| `version` | 输出版本 |
| `doctor` | 检查本地开发环境 |
| `init` | 创建含 YAML 配置的开发者项目 |
| `dev` | 无 PyTRIO/Go 的本地接口验证 |
| `inspect` | 查看保存的运行摘要与失败项 |
| `eval` / `train` | 本地闭环采集 / dry-run 批次验证 |
| `replay` | 回放 episode |
| `pytrio-doctor` / `pytrio-smoke` | PyTRIO 连接与最小推理 |
| `external-eval` / `external-train` | 外部 Harness 评测 / 多步训练 |
| `serve` / `worker` | pull-based Control Plane |
| `distributed-smoke` | 多 worker 端到端实验 |
| `agent` | Go worker 使用的 Python sidecar |
| `go-distributed` | Go 静态分片实验 |

## 9. 运行产物

```text
runs/<run-id>/
├── config.json
├── provenance.json
├── metrics.jsonl
├── swanlog/
├── harness_runs.jsonl
├── harness_runs/index.json
├── training/
├── steps/
├── workers/
└── summary.json
```

`harness_runs.jsonl` 是完整轨迹的唯一权威副本；prompt token ids 以相邻请求的
公共前缀 + suffix 增量编码，读取时由 `HarnessRun.from_dict` 无损还原。
`harness_runs/index.json` 只保存 run id、任务、奖励、调用数和错误等轻量索引，
不再重复写逐条完整 JSON。

`metrics.jsonl` 是始终写入的权威指标来源。SwanLab 可配置 `local`、`offline`、
`online` 或 `disabled`；云端图表设置见 [swanlab.md](swanlab.md)。

## 10. 开发与验证

```powershell
python -m pytest
ruff check .
ruff format --check .

go -C go vet ./...
go -C go test ./...
$env:GOOS="linux"; $env:GOARCH="amd64"; go -C go build ./...
```

Linux 运行时与网络集成测试分别用 `TRAILRIG_RUNTIME_TEST=1` 和
`TRAILRIG_NET_TEST=1` 显式开启。实验记录见 `docs/experiments/`，开发计划见
[development-plan.md](development-plan.md)。
