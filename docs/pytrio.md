# PyTRIO 接入

## 定位

PyTRIO 是托管式 LLM 后训练引擎，提供：

- 真实 token 采样和 response logprobs
- LoRA SFT、importance sampling、PPO 和自定义损失
- 同步与异步采样/训练客户端
- checkpoint、断点续训和权重下载
- OpenAI-compatible 推理接口

TrailRig 将它作为可选训练后端，不作为核心运行时依赖。

## 当前接入范围

```text
TrailRig RolloutEngine
  -> PyTriOActor
  -> PyTRIO SamplingClient
  -> Episode / GRPO advantage
  -> PyTRIOOptimizer
  -> importance_sampling Datum
  -> PyTRIO TrainingClient
```

该适配器保留真实 prompt/response token IDs 和 logprobs，并将 prompt/tool
observation token 的 advantage 清零，只训练 assistant response。

## 隔离安装

PyTRIO 依赖 `transformers`、`modelscope` 和 Pydantic。建议使用项目专用虚拟环境，
避免改变 Codex 或其他应用的全局依赖：

```powershell
python -m venv .venv-pytrio
.\.venv-pytrio\Scripts\python -m pip install -e ".[pytrio,dev]"
```

## 登录

交互式登录：

```powershell
.\.venv-pytrio\Scripts\trio.exe login
```

或者只在当前终端注入密钥：

```powershell
$env:PYTRIO_API_KEY = "<your key>"
```

不要把 API Key 写入仓库或发送到聊天中。

## 第一轮测试

检查 SDK、凭据和连接：

```powershell
.\.venv-pytrio\Scripts\python -m trailrig pytrio-doctor --connect
```

执行一次小推理：

```powershell
.\.venv-pytrio\Scripts\python -m trailrig pytrio-smoke `
  --model Qwen/Qwen3.5-4B `
  --max-tokens 32
```

执行一个 Counter 任务的真实采样与单次 GRPO 更新：

```powershell
.\.venv-pytrio\Scripts\python -m trailrig pytrio-counter-rl `
  --model Qwen/Qwen3.5-4B `
  --group-size 4 `
  --max-tasks 1 `
  --max-tokens 128 `
  --learning-rate 1e-5
```

该命令会产生实际平台费用。默认只采样一个任务、一组四条轨迹。
如果内置任务对模型太简单，可以用隐藏中间结果的大数任务产生
同组成功/失败差异：

```powershell
.\.venv-pytrio\Scripts\python -m trailrig pytrio-counter-rl `
  --task-file tasks/pytrio_counter_medium.json `
  --group-size 8 `
  --max-tasks 1 `
  --max-tokens 128 `
  --learning-rate 1e-5
```

GRPO 只在同一任务的部分轨迹成功、部分失败时产生有效学习信号。若输出中的
`has_learning_signal` 为 `false`，说明该组全成功或全失败；应调整任务难度，
而不是绕过检查强行发送零优势更新。

## 验证标准

一次成功的 smoke 需要满足：

1. 每条模型输出包含非空 token IDs 和 logprobs。
2. 同一任务的四条轨迹共享一个 group。
3. 至少一条轨迹成功、至少一条失败，产生非零 advantage。
4. Datum 的 input、target、logprob 和 advantage 长度一致。
5. `forward_backward` 与 `optim_step` 均成功。
6. 保存 checkpoint，保存后的权重可以被 SamplingClient 加载。

## 当前限制

当前 `pytrio-counter-rl` 仍然运行 TrailRig 自己的 Agent Loop。它适合验证 PyTRIO
训练后端，但还不是 Hugging Face 文章中的“原版 Harness + 模型代理”模式。

下一阶段应增加 OpenAI-compatible forwarding proxy，让 OpenCode 等原版 Harness
直接请求 PyTRIO 权重，并由代理记录每一轮真实 token trace。

PyPI 上的 PyTRIO SDK 当前没有声明 SPDX 许可证。项目应将其作为托管服务依赖使用，
不要复制或再分发其实现代码。

