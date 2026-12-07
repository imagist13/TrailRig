# Pi 1.5.2 接入

## 目标

Pi 是由 Earendil Works 维护的终端编码 Agent Harness。TrailRig 不修改 Pi，
而是在每次任务中生成独立的 Pi agent 配置，让 Pi 通过 OpenAI-compatible
ModelGateway 请求当前训练模型。

```text
Pi 1.5.2 process
  -> PI_CODING_AGENT_DIR/models.json
  -> TrailRig ModelGateway
  -> PyTRIO SamplingClient
  -> GatewayExchange trajectory
  -> Pi file verifier
```

Pi 源码与 npm 包使用 MIT 许可证。

## 固定版本安装

仓库把 Pi 安装在 `.tools/pi`，不修改全局 npm：

```powershell
.\scripts\install_pi.ps1
```

等价命令：

```powershell
npm install `
  --prefix .tools/pi `
  --ignore-scripts `
  --no-audit `
  --no-fund `
  "@earendil-works/pi-coding-agent@1.5.2"
```

要求 Node.js `>=22.19.0`。

## Gateway 配置

每次启动 Pi 前，`examples/pi_harness.py` 会生成隔离的 `models.json`：

- Provider ID：`trailrig`
- API：`openai-completions`
- Base URL：当前本地 Gateway
- API Key：通过 `$OPENAI_API_KEY` 环境变量解析
- Session：通过 `X-TrailRig-Session-ID` 请求头关联轨迹

Pi 使用参数：

```text
--provider trailrig
--model <TRAILRIG_MODEL>
--print
--no-session
--offline
--tools read,write,ls
```

首版刻意不向 Pi 暴露 shell。验证通过后，再按任务类型开启 `powershell`、
`edit`、`grep` 等工具。

## 运行

真实 PyTRIO 模型：

```powershell
$env:PYTHONPATH = "src"
python -m trailrig external-eval --config configs/pi_smoke.json
```

该配置启动两个独立 Pi 进程，要求 Pi 使用 `write` 创建内容为 `42` 的
`answer.txt`。验证器直接读取 Pi 工作区，不信任模型的自报结果。

难度校准：

```powershell
python -m trailrig external-eval --config configs/pi_calibrate.json
```

真实非零训练：

```powershell
python -m trailrig external-train --config configs/pi_train_mixed.json
```

评测已保存的 Pi adapter：

```powershell
python -m trailrig external-eval `
  --config configs/pi_calibrate.json `
  --model-path "trio://..."
```

## Go 静态分片沙箱路径

`harness.recipe: "pi"` 让 Go worker 在自研沙箱里运行 Pi：recipe 校验固定版本的
Pi bundle 与 Node 运行时存在，注入 `PI_OFFLINE=1`、`PI_TELEMETRY=0`，并把 Node
安装目录（含 symlink 的中间目录）只读挂载进空 rootfs。该 recipe 只支持
host-toolchain 模式；镜像模式会被明确拒绝。同一机制也提供 `claude_code`
与 `codex` recipe，见 [go-runtime.md](go-runtime.md#123-harness-recipe)。

```powershell
python -m trailrig go-distributed `
  --config configs/pi_go_calibrate.json `
  --workers 2 `
  --run-name pi-go-base-2
```

Linux 宿主要求：root（M1 不做 rootless）、cgroup v2 unified、Node.js 22.19.0、
Python 环境内安装 `pytrio`。Pi 的模型凭据只放在仓库外（安装脚本以 `0600`
复制到 `/root/.pytrio/config.toml`），不写入仓库：

```bash
WIN_HOME=/mnt/c/Users/<you> bash go/wsl-setup-node-pytrio.sh
```

评测一步训练后的 adapter：

```powershell
python -m trailrig go-distributed `
  --config configs/pi_go_calibrate.json `
  --workers 2 `
  --no-train `
  --model-path "trio://run_j9fsxichjyl4/sampler_weights/pi-go-base-2-go-distributed-step-1" `
  --run-name pi-go-adapter-1
```

同一次运行内做多步训练，步与步之间热切换 sampler 权重：

```powershell
python -m trailrig go-distributed `
  --config configs/pi_go_calibrate.json `
  --workers 2 `
  --steps 3 `
  --save-every 1 `
  --run-name pi-go-multistep
```

每一步训练后，编排器把新 checkpoint 通过 `POST /v1/admin/sampler` 推给所有
sidecar，下一轮采样立即使用新权重；每步的 rollout 与训练产物保存在
`go-distributed/steps/<step>/`。

两个 worker 按 `fnv1a(task_id) % 2` 静态分片（本校准集为 8/4），全程不启动
Docker，harness 在 Go 运行时（namespaces + overlayfs + cgroup v2 + pivot_root）
中执行。训练链按 `len(tokenizer)` 过滤词表外 token：Qwen 3.5 的
`vocab_size=248044` 不包含 added tokens，实际采样会到 248069，若按
`vocab_size` 过滤会静默丢弃全部链。

## 工具调用兼容

Qwen 原生模板使用：

```xml
<tool_call>
<function=write>
<parameter=path>
answer.txt
</parameter>
<parameter=content>
42
</parameter>
</function>
</tool_call>
```

Gateway 把它转换为 OpenAI `tool_calls` 返回给 Pi。在下一轮请求中，Pi 发送
OpenAI 标准的字符串型 `function.arguments`，Gateway 会把它解析为 Qwen
模板需要的 mapping，但训练轨迹仍保留 Pi 的原始请求。

## 当前限制

- 仅验证 `read/write/ls`，尚未开放 shell 和代码编辑任务。
- `external-eval` / `external-train`（legacy 本地路径）仍直接在宿主机运行 Pi；
  只有 `go-distributed` 路径把 Pi 放进 Go 沙箱。沙箱仅挂载只读 host toolchain
  和可写 workspace，没有独立网络命名空间（Pi 需要访问本机 Gateway）。
- streaming 工具调用由完整模型响应模拟，尚未逐 token 流式转换。
- 前缀严格一致的 Pi 调用会拼接为连续 Episode；上下文重写或不满足前缀时会安全回退到
  per-model-call 样本。

## 已验证结果

Pi 1.5.2 + Qwen/Qwen3.5-4B 的校准集包含 3 个任务、每组 4 条轨迹：

```text
baseline overall success: 83.3%
arithmetic expression:    75.0%
exact token copy:        100.0%
JSON formatting:          75.0%
```

从包含非零优势的算术和 JSON 任务执行一次真实 PyTRIO LoRA 更新：

```text
rollout success:          75.0%
loss tokens:               955
max absolute advantage:    0.999998
continuous episodes:       4
per-call fallback:         4
```

一步 adapter 在相同校准集上的整体成功率仍为 83.3%，算术任务为 50%，JSON
任务为 100%。这证明训练与 checkpoint 加载链路可用，但单步结果不足以证明能力提升。

### Go 沙箱路径（Linux + cgroup v2）

同一校准集（3 个任务 × 4 条轨迹 = 12 个 episode）在两个 Go worker 上重跑：

```text
base (pi-go-base-2)
  completed:               12/12
  success:                 83.3% (10/12)
  shard counts:            8 / 4
  model calls:             23
  tool calls:              11
  response tokens:         1687
  trainable examples:      8
  loss tokens:             1471
  max absolute advantage:  1.732
  objective proxy:         -0.0598
  checkpoint:              trio://run_j9fsxichjyl4/sampler_weights/pi-go-base-2-go-distributed-step-1
```

用该 checkpoint 在原校准集上评测（`--no-train --model-path`）：

| 任务 | base | adapter |
|---|---|---|
| arithmetic expression | 3/4 | 0/4 |
| exact token copy | 4/4 | 4/4 |
| JSON formatting | 3/4 | 4/4 |
| **总体** | **10/12 (83.3%)** | **8/12 (66.7%)** |

单次更新只有 8 条训练样本、1471 个 loss token，算术任务的退化与 JSON 任务的
提升都应视为采样噪声，不足以证明能力变化。这组对照验证的是完整链路：静态分片
执行、Pi 在 Go 沙箱中运行、Gateway 轨迹采集、连续 Episode 拼接、词表外过滤、
一次 LoRA 更新以及 checkpoint 重新加载。

