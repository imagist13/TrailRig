<p align="center">
  <img src="docs/assets/logo.svg" width="620" alt="TrailRig">
</p>

# TrailRig

**让现有 Agent Harness 直接成为可训练、可验证的 RL 环境。**

TrailRig 不在 Agent 内部加钩子。Pi、Claude Code、Codex 或任意支持标准模型
协议的 Harness 原样运行；TrailRig 记录真实模型调用、工具结果与奖励，再把这些
轨迹交给 GRPO 和 PyTRIO 训练。

`v0.5.2` · Python `>=3.11` · MIT

![TrailRig 训练闭环](docs/assets/trailrig-overview.svg)

> 概念架构图。协议、运行时和实现细节见[技术指南](docs/technical-guide.md)。

## 为什么用 TrailRig

- **不改 Harness**：只用 HTTP 接入模型，不要求修改 Agent 代码。
- **只训练真实输出**：保留 token ids、logprobs 和工具调用；prompt 与工具观察
  不计算策略损失。
- **失败可区分**：基础设施失败保留用于诊断，不污染训练；模型失败仍可评分。
- **训练闭环完整**：任务、采样、奖励、轨迹、GRPO、LoRA 和热切换都在一条链路中。
- **可换运行环境**：本地脚本、外部 Harness、Control Plane 或 Linux Go 沙箱。

## 快速开始

安装 TrailRig，并在无 PyTRIO、无 Go、无 Linux 沙箱的环境中完成首次运行：

```powershell
python -m pip install -e .
trailrig doctor
trailrig init my-agent
cd my-agent
trailrig dev
trailrig run
trailrig inspect runs/<run-id>
```

生成的 `trailrig.yaml`、`harness.py` 和任务文件都是普通项目文件。替换
`harness.py` 即可接入自己的 CLI Agent；本地模式是进程隔离，不是安全沙箱。
`trailrig run` 使用现有 Go sandbox，`trailrig train` 继续使用现有 PyTRIO
训练闭环；两者需要 Linux/WSL 和 Go 二进制。

仓库维护者验证完整本地闭环：

```powershell
python -m trailrig eval --config configs/mini_tool.json
```

验证外部 Harness + ModelGateway：

```powershell
python -m trailrig external-eval --config configs/external_counter.json
```

验证 Linux Go 容器式沙箱与静态分片：

```powershell
python -m trailrig go-distributed `
  --config configs/go_counter.json `
  --workers 2 --max-tasks 2 --split train --no-train
```

真实训练还需要 PyTRIO：

```powershell
python -m pip install -e ".[pytrio,server,tracking,dev]"
python -m trailrig pytrio-doctor --connect
```

安装、登录和验证步骤见 [PyTRIO 文档](docs/pytrio.md)。

## 运行方式

| 场景 | 入口 | 适合 |
|---|---|---|
| 本地闭环 | `eval` / `train` | 开发与数据链路验证 |
| 外部 Harness | `external-eval` / `external-train` | Pi、Claude Code、Codex |
| 控制面 | `serve` + `worker` | pull-based 多 Worker |
| Go 容器式沙箱 | `go-distributed` | Linux 隔离运行时 + 静态分片训练 |

Go 路径承担 **容器式沙箱运行时** 的角色：`trailrigd` 负责静态分片调度，
`trailrig-worker` 执行 episode，并通过 namespaces、overlayfs、cgroup v2
提供文件系统、进程、网络和资源隔离。它不依赖 Docker daemon，支持
`host`/`none`/`bridge` 网络与独立评分沙箱。细节见
[Go 运行时文档](docs/go-runtime.md)。

## 已确认的能力

- Pi 1.5.2 + Qwen/Qwen3.5-4B 已完成真实 PyTRIO LoRA 更新与 checkpoint 加载。
- HumanEval held-out 已完成 base 与 seed 42 对照：`89.06% → 96.88%`。
  这是单 seed 的正向信号，尚未满足双 seed 显著性门槛。
- Go bridge 网络已验证 Gateway DNAT、DNS/NAT、8 并发 IP 隔离和资源清理。
- Claude Code 与 Codex 已通过真实 CLI + 本地假 Gateway 协议冒烟。
- Terminal-Bench hard pilot 已验证官方参考解和通用隐藏 pytest 评分链路。

实验记录：

- [HumanEval held-out 运行](docs/experiments/p1-run-2026-12-04-partial.md)
- [Terminal-Bench hard pilot](docs/experiments/terminal-bench-hard-pilot.md)

## 项目结构

```text
src/trailrig/    Python 核心：Gateway、训练、控制面、sidecar
go/              Go 容器式沙箱、静态分片控制面与 worker
configs/         实验与运行时配置
tasks/           任务集与 hard benchmark 数据
examples/        测试 Harness 与 Pi 启动器
docs/            技术文档、实验记录和开发计划
```

## 文档

| 文档 | 内容 |
|---|---|
| [开发者指南](docs/developer-guide.md) | YAML 配置、`init/dev/inspect` 与公开 API |
| [发布指南](docs/releasing.md) | PyPI Trusted Publishing 与发布门禁 |
| [技术指南](docs/technical-guide.md) | 架构、契约、配置、CLI、产物和开发流程 |
| [架构说明](docs/architecture.md) | Agent loop、轨迹与训练设计 |
| [协议接入](docs/protocols.md) | Chat / Anthropic Messages / Responses |
| [Go 运行时](docs/go-runtime.md) | 沙箱、cgroup、bridge 网络与静态分片 |
| [Pi 接入](docs/pi.md) | Pi 安装、Gateway 配置与工具调用 |
| [PyTRIO](docs/pytrio.md) | 安装、登录、验证与 LoRA 训练 |
| [SwanLab](docs/swanlab.md) | 本地/云端指标与故障隔离 |
| [开发计划](docs/development-plan.md) | 当前优先级、验收标准与风险 |

## 当前边界

- Go 运行时仅支持 Linux；Windows 可编译，不能直接执行沙箱。
- Go `bridge` 网络还未提供 gateway-only 出网白名单。
- 尚未实现 seccomp/AppArmor、rootless 和跨机器共享存储。
- 真实训练后端目前是 PyTRIO。

## 开发

```powershell
python -m pytest
ruff check .
ruff format --check .

go -C go vet ./...
go -C go test ./...
```

## License

MIT
