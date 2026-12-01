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
- Pi 仍直接运行在宿主机工作区，不是容器沙箱。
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

