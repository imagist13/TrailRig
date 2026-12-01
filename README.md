# TrailRig

TrailRig（轨迹台）是一个面向 LLM Agent 的 Harness-first 强化学习框架。

它把任务、环境、工具执行、模型策略、奖励和训练后端拆成稳定契约：

```text
TaskSource -> RolloutEngine -> Harness -> Reward -> GRPO Trainer
                   |             |
                   v             v
                 Actor      Trajectory / Artifact Store
```

当前版本是第一个可运行 MVP，使用纯 Python 标准库实现了完整链路：

- 结构化 Agent action 与 JSON 解析
- 本地 Counter Harness 和工具注册表
- 分组轨迹采集、规则奖励与统计
- token span、loss mask 和组内归一化优势
- GRPO 训练批准备与可替换 Optimizer 接口
- JSONL 轨迹持久化、Run 目录和 episode 回放

v0.2 增加了外部 Harness 主架构：

- 本地 OpenAI-compatible ModelGateway
- 原版外部 Harness 子进程与独立工作区
- PyTRIO token/logprob 后端
- GatewayExchange 轨迹与基础设施失败隔离
- 外部 Harness 轨迹到 GRPO/PyTRIO Datum 的转换

## 快速开始

```powershell
$env:PYTHONPATH = "src"
python -m trailrig eval --config configs/mini_tool.json
python -m trailrig train --config configs/mini_tool.json
python -m trailrig train --config configs/mixed_counter.json
python -m trailrig replay runs/<run-id>/episodes/<episode-id>.json
python -m trailrig external-eval --config configs/external_counter.json
python -m trailrig external-eval --config configs/external_counter_pytrio.json
python -m trailrig external-eval --config configs/pi_smoke.json
python -m trailrig external-eval --config configs/pi_calibrate.json
python -m trailrig external-train --config configs/pi_train_mixed.json
```

也可以安装为可编辑包：

```powershell
python -m pip install -e ".[dev]"
trailrig eval --config configs/mini_tool.json
```

`eval` 会执行三个任务、每个任务采样两组，并把结果写到 `runs/`。
`train` 当前使用 `DryRunOptimizer`，负责验证 token 批次、分组奖励和优势计算；
它不会更新模型权重，真实优化器通过 `PolicyOptimizer` 接口接入。
`mixed_counter.json` 会注入可控失败样本，因此训练批包含非零的组内优势信号。

## PyTRIO 真实训练测试

PyTRIO 是可选后端，不进入默认依赖。隔离安装和最小真实训练步骤见
[docs/pytrio.md](docs/pytrio.md)。

```powershell
python -m trailrig pytrio-doctor --connect
python -m trailrig pytrio-smoke --model Qwen/Qwen3.5-4B --max-tokens 32
python -m trailrig pytrio-counter-rl --group-size 4 --max-tasks 1
```

## 运行产物

```text
runs/<run-id>/
├── config.json
├── episodes.jsonl
├── episodes/<episode-id>.json
├── summary.json
└── training/
    ├── batch.json
    ├── examples.jsonl
    └── summary.json
```

每个 episode 保存完整对话、模型补全、结构化 action、工具结果、奖励组成和退出原因。

## 开发

```powershell
python -m pytest
ruff check .
```

## 当前限制

- 内置环境是用于验证闭环的 Counter 任务，本地 Harness 不是安全沙箱。
- 当前 Actor 是确定性脚本，尚未接入 Hugging Face、vLLM 或 HTTP 模型。
- `DryRunOptimizer` 只验证批数据和指标，不会产生梯度更新。
- 并发 rollout、Docker 隔离、权重同步和 checkpoint 恢复属于下一阶段。

更多设计说明见 [docs/architecture.md](docs/architecture.md)。
v0.2 外部 Harness 架构见
[docs/v0.2-architecture.md](docs/v0.2-architecture.md)。
Pi 1.5.2 接入见 [docs/pi.md](docs/pi.md)。
v0.3 split、provenance、多步训练和容器方案见
[docs/v0.3-experiment.md](docs/v0.3-experiment.md)。
v0.4 控制面、双 Worker 和统一垂直切片见
[docs/v0.4-unified-slice.md](docs/v0.4-unified-slice.md)。
首个真实 HumanEval adapter pilot 见
[docs/experiments/humaneval-pilot.md](docs/experiments/humaneval-pilot.md)。
SwanLab 实验追踪见 [docs/swanlab.md](docs/swanlab.md)。

