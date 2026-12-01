# SwanLab Tracking

## 目标

SwanLab 是 TrailRig 的可选观测后端。SQLite、JSONL 和 Run 目录仍然是实验状态的
权威来源；SwanLab 用于指标可视化、配置比较、硬件监控和多人协作。

## 安装

```powershell
python -m pip install -e ".[tracking]"
```

当前验证版本：

```text
swanlab==0.10.6
```

## 配置

在 external config 中增加：

```json
{
  "tracking": {
    "kind": "swanlab",
    "project": "TrailRig",
    "mode": "local",
    "tags": ["pi", "humaneval"]
  }
}
```

支持模式：

- `offline`：无需账号，本地记录，之后可执行 `swanlab sync <run-dir>`。
- `local`：本地运行。
- `online`：同步云端；需要 `swanlab login` 或环境凭据。
- `disabled`：完全关闭。

默认使用 `local`，因此自动化实验不依赖网络，并且可以被 `swanlab watch`
直接读取。`offline` 用于稍后执行 `swanlab sync`；它不会出现在本地离线看板中。

## 指标

每次运行始终写入：

```text
runs/<run-id>/metrics.jsonl
runs/<run-id>/swanlog/
```

核心命名空间：

```text
rollout/*
eval/*
train/*
scheduler/*
quality/*
```

## 示例

```powershell
python -m trailrig external-eval --config configs/external_counter.json
python -m trailrig external-train --config configs/pi_humaneval.json
```

本地同步到 SwanLab：

```powershell
swanlab sync runs/<run-id>/swanlog/run-*
```

## 故障隔离

- SwanLab 初始化失败时，JSONL 指标继续记录。
- 默认 `fail_open=true`，观测后端故障不会中断训练。
- 不记录 API Key、Authorization Header 或完整环境变量。

