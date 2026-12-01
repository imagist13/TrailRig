# HumanEval Harness Adapter Pilot

## 实验目的

验证 TrailRig 是否能通过真实 Pi Harness 和隐藏测试：

1. 找到对基础模型部分可解的任务。
2. 产生非零 GRPO 优势。
3. 训练 Pi 专用 LoRA adapter。
4. 在未参与训练的 held-out 任务上比较 base 和 adapter。

## 数据与隔离

来源：Hugging Face `openai/openai_humaneval`。

12 个任务：

| Split | Tasks |
|---|---:|
| train | 6 |
| dev | 3 |
| test | 3 |

Pi 只看到函数签名和公开题面，创建 `solution.py`。隐藏测试位于
`payload.verification`，Runner 在写入 Harness 环境和 workspace 前会将其移除。

隐藏测试由宿主独立 Python 子进程执行：

- `python -I -S`
- 15 秒超时
- 最小环境变量
- AST 限制 import
- 移除 `open`、`eval`、`exec`、`compile` 等敏感 builtin

这不是强安全容器；下一版本应恢复 Runtime 隔离。

## 训练任务校准

前 4 个 train 任务，每组 4 次：

| Task | Success |
|---|---:|
| humaneval-000 | 3/4 |
| humaneval-001 | 3/4 |
| humaneval-003 | 4/4 |
| humaneval-004 | 4/4 |

选择 `humaneval-000` 和 `humaneval-001` 训练。

## 训练

```text
steps: 2
group_size: 4
seed: 42
Pi: 1.5.2
Model: Qwen/Qwen3.5-4B
```

Step 1：

```text
success: 75%
model calls: 27
response tokens: 3,309
trainable examples: 27
update: success
```

Step 2：

```text
success: 100%
model calls: 21
response tokens: 2,218
trainable examples: 0
update: skipped because the group had no reward variance
```

Checkpoints：

```text
trio://run_l5wkh0g4clom/sampler_weights/trailrig-20261201-150708-51acff-step-1
trio://run_l5wkh0g4clom/sampler_weights/trailrig-20261201-150708-51acff-step-2
```

## Held-out 结果

dev 三个任务：

```text
base:    12/12
adapter: 12/12
```

test 三个任务：

```text
base:     8/12 = 66.7%
adapter: 10/12 = 83.3%
```

提升集中在 `humaneval-010 make_palindrome`。将该任务扩大到每组 8 次：

| Model | Success | Mean model calls | Response tokens |
|---|---:|---:|---:|
| base | 3/8 = 37.5% | 7.50 | 12,141 |
| adapter | 5/8 = 62.5% | 2.75 | 3,178 |

合并所有实际 held-out attempts：

```text
base:    23/28 = 82.1%
adapter: 25/28 = 89.3%
```

## 解释与限制

- 这是单 seed pilot，不能作为统计显著结论。
- `make_palindrome` 的 base 样本曾出现长工具循环；adapter 明显更早收敛。
- dev 任务 base 已全部成功，因此没有提升空间。
- 当前测试依赖 Python 子进程限制，不等同于安全容器。
- 需要更多任务、更多 seed 和置信区间才能形成正式研究结果。

