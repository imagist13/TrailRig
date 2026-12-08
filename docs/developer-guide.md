# TrailRig 开发者指南

> 版本：v0.5.2 Developer Preview

TrailRig 0.5 提供一条不依赖 PyTRIO、Go 或 Linux 的本地开发路径。它用于接入
自己的 CLI Agent、验证任务与奖励，并生成可检查的轨迹。

## 快速开始

```bash
pip install trailrig
trailrig doctor
trailrig init my-agent
cd my-agent
trailrig dev
trailrig run
trailrig inspect runs/<run-id>
```

首次生成的项目包含：

```text
my-agent/
├── trailrig.yaml
├── harness.py
├── rewards/counter.py
├── tasks/counter.json
├── runs/
└── README.md
```

`trailrig.yaml` 是开发者配置入口。YAML 中的相对路径以该文件所在目录为根。

```yaml
schema_version: 1
name: my-agent
task_file: tasks/counter.json
output_dir: runs
group_size: 1

backend:
  kind: mock
  model: mock-counter-v1

harness:
  name: counter
  command:
    - "{python}"
    - "{project_root}/harness.py"
  result_file: trailrig_result.json
  timeout_seconds: 60
  network: host
  env:
    TRAILRIG_MAX_TURNS: "4"

reward:
  kind: python
  class: rewards.counter:CounterReward

training:
  algorithm: grpo
  optimizer: dry_run

runtime:
  mode: sandbox
  workers: 1
  capacity: 1
  timeout_seconds: 900
```

`{python}` 会替换为运行 TrailRig 的 Python 解释器，`{project_root}` 会替换为
`trailrig.yaml` 所在目录。

## 命令

| 命令 | 作用 |
|---|---|
| `trailrig version` | 输出版本 |
| `trailrig doctor` | 检查 Python、模板、可选依赖和项目配置 |
| `trailrig init <dir>` | 从 wheel 内置模板创建项目 |
| `trailrig dev` | 使用本地进程运行一个任务 |
| `trailrig run` | 使用配置的 Go sandbox 运行真实评测 |
| `trailrig eval` | `run` 的评测别名 |
| `trailrig train` | Go sandbox + PyTRIO/GRPO 真实训练 |
| `trailrig inspect <run>` | 查看任务、奖励、调用次数和失败项 |

`doctor` 中 PyTRIO、Go 和 Linux 沙箱是可选项。缺少它们不会阻止 `trailrig dev`。

`dev` 与 `run` 的语义不同：

- `dev` 使用 `LocalHarnessRunner`，适合快速接入和调试。
- `run` 使用现有 Go static-shard、sidecar、worker 和 sandbox 路径。
- `train` 在同一 Go 路径上调用现有 PyTRIO/GRPO 更新与 checkpoint 流程。

`run` 和 `train` 需要 Linux/WSL，以及可访问的 Go 项目目录或预编译
`trailrigd` / `trailrig-worker`。可在 YAML 中设置：

```yaml
runtime:
  mode: sandbox
  go_dir: /path/to/TrailRig/go
  bin_dir: /path/to/TrailRig/go/bin
  state_dir: .trailrig/state
```

也可以使用 `TRAILRIG_GO_DIR` 和 `TRAILRIG_BIN_DIR` 环境变量。源码安装时会自动
发现当前仓库的 `go/`；预编译部署可以只提供 `bin_dir`。

## Harness 契约

Harness 从环境变量读取任务和运行信息，并把结果写入
`TRAILRIG_RESULT_FILE`：

- `TRAILRIG_TASK_JSON`
- `TRAILRIG_TASK_INSTRUCTION`
- `TRAILRIG_RESULT_FILE`
- `TRAILRIG_WORKSPACE`
- `TRAILRIG_MODEL`
- `OPENAI_BASE_URL` / `OPENAI_API_KEY`
- `ANTHROPIC_BASE_URL` / `ANTHROPIC_API_KEY`

本地模式是进程隔离，不是安全沙箱。不受信任代码必须使用 Linux Go Runtime。

## Python API

稳定入口位于 `trailrig.api`：

```python
from trailrig.api import DeveloperConfig, Reward, RunResult, inspect, run

result = run("trailrig.yaml")
report = inspect(result["run_dir"])

# 真实 Go sandbox；train=True 时执行现有 PyTRIO/GRPO 更新
from trailrig.api import run_sandbox
sandbox_result = run_sandbox("trailrig.yaml", train=False)
```

`TrailRig 0.5.2` 只承诺 `trailrig.api` 中的契约；其他模块仍属于内部实现，可能在
后续版本调整。

## 项目级插件

Reward 和采样式 ModelBackend 可以直接使用项目 Python 代码。

```yaml
reward:
  kind: python
  class: rewards.my_reward:MyReward

backend:
  kind: python
  class: backends.my_backend:MyBackend
```

Reward 实现：

```python
from trailrig.api import RewardResult, RunResult, Task


class MyReward:
    def score(self, task: Task, run: RunResult) -> RewardResult:
        ...
```

ModelBackend 实现：

```python
from trailrig.api import ChatCompletionRequest, GatewayCompletion


class MyBackend:
    model_version = "my-backend-v1"

    def complete(
        self,
        request: ChatCompletionRequest,
        *,
        session_id: str = "default",
    ) -> GatewayCompletion:
        ...
```

项目级 ModelBackend 当前只支持采样。训练继续使用 `backend.kind=pytrio` 和现有
Go sandbox + PyTRIO/GRPO 路径。

## 当前边界

- 自定义训练后端插件仍属于后续范围；当前训练后端是 PyTRIO。
- CLI Harness 必须自行通过 ModelGateway 发起模型请求。
- `trailrig dev` 默认只运行一个任务，使用 `--max-tasks` 可扩大本次验证范围。
