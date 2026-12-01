# TrailRig Architecture

## 1. 设计目标

TrailRig 将 Agent 的工程执行层与强化学习算法层解耦。任务评测、轨迹采样和训练都使用同一组数据契约，避免评测脚本、环境适配器和训练代码彼此复制。

核心约束：

1. 模型生成与工具执行分离。
2. 只对模型生成的 token 计算策略损失。
3. 奖励、模型、Harness 和任务都有可追踪版本。
4. 轨迹先分组，再计算 GRPO 优势。
5. 训练后端可替换，首版提供 dry-run 验证器。

## 2. 模块边界

| 模块 | 当前实现 | 责任 |
|---|---|---|
| TaskSource | `JsonTaskSource` | 加载静态任务 |
| Actor | `ScriptedCounterActor` | 生成补全和 token trace |
| Harness | `CounterHarness` | 暴露工具、维护 episode 状态 |
| Reward | `CounterReward` | 计算可验证奖励 |
| Rollout | `RolloutEngine` | 执行 Agent loop、按任务分组 |
| Trainer | `GRPOTrainer` | 奖励归一化、构造 token 训练样本 |
| Optimizer | `DryRunOptimizer` | 验证训练批，预留真实后端接口 |
| Storage | `RunStore` | 持久化配置、轨迹、指标和训练数据 |

## 3. Agent Loop

```text
reset(task)
  -> system + task instruction + initial observation
  -> actor.generate(prompt)
  -> JSON action parser
  -> harness.step(action)
  -> append assistant output + tool observation
  -> repeat until done or max_steps
  -> reward.score(task, episode)
```

解析失败不会被实现为框架崩溃。它会生成一条失败的 tool observation，使策略有机会在下一轮修正。

## 4. 轨迹与训练契约

每个 `Turn` 都保留：

- 完整 prompt messages
- prompt token IDs
- response token IDs
- response logprobs
- 结构化 action
- tool result 和 observation

`GRPOTrainer` 将相同 `group_id` 的 episode 聚合，使用总体标准差进行奖励归一化：

```text
advantage = (reward - group_mean) / (group_std + epsilon)
loss_mask = [0] * prompt_tokens + [1] * response_tokens
```

若一个组内奖励完全相同，则 advantage 为 0，避免数值噪声产生虚假训练信号。
同一任务的所有采样共享一个 `group_id`，每个采样的编号只记录在
`sample_index` 元数据中，不能把不同采样拆成独立组。

## 5. 下一阶段

### 模型后端

- `TransformersActor`：单机模型推理与 logprob 采集。
- `VLLMActor`：高吞吐 rollout 和分布式采样。
- `OpenAIActor`：黑盒评测与 API 模型基线。

### 真实优化器

- `TRLOptimizer`：小规模 GRPO。
- `VerlOptimizer`：带权重同步的分布式训练。
- checkpoint、resume 和 optimizer state 持久化。

### Harness

- Shell、文件读写、补丁应用和测试执行工具。
- 工作区快照、artifact 收集、超时和进程树清理。
- Docker 或 microVM 沙箱，以及网络和文件系统策略。

### 调度与质量

- asyncio 并发 rollout 与限流。
- 任务 shard、失败重试和断点续跑。
- pass@k、分组奖励方差、工具错误率和 token 成本指标。
- 固定 seed 回放和 reward hacking 回归任务。

