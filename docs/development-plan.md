# TrailRig 开发计划

> 日期：2026-12-04
> 状态：M1 与 P0 完成；P1 seed 42 已完成并观察到正向 held-out 提升，seed 43 按用户要求停止
> 关联：[go-runtime.md](go-runtime.md) · [pi.md](pi.md) · [protocols.md](protocols.md)

## 1. 方向与判断

当前对比结论没有变：

- **要可掌控的 harness-first RL 平台**：继续投 TrailRig。
- **要立刻展示 SWE-Gym 级可信结果、五个 harness 开箱**：Rondo-RL 仍占优。

Rondo 的核心机制（前缀保留、`max_turns`、词表外过滤、静态分片、真实 harness、
多步权重推送、skills）已经基本移植；TrailRig 独有的是失败隔离 `-1.0`、
三种模型协议、provenance、SwanLab、自研 Go 运行时和可验证的 cgroup/overlay 路径。

因此下一阶段的目标不是继续铺功能，而是：

1. ~~补齐最后的结构性隔离缺口（veth/bridge/NAT）~~（已完成）；
2. **用一次可验证的训练结果证明平台有效**；
3. 再做 seccomp/rootless 等生产化加固。

如果下一轮真实训练仍然没有提升，Rondo 的“已有真实结果”会变成决定性优势，
届时应重新评估投入方向，而不是继续加功能。

## 2. 当前基线

### 已验证

| 能力 | 状态 | 证据 |
|---|---|---|
| Go 静态分片 e2e | ✅ | 2 worker / 2 shard / 4 episode，run.json 可读回，无 Docker |
| cgroup v2 限额与回收 | ✅ | WSL2 unified cgroup，memory/OOM/timeout 测试通过 |
| overlayfs + pivot_root + init/reaper | ✅ | WSL2 集成测试 |
| Pi 真实闭环 | ✅ | 12 episode，一次 PyTRIO LoRA 更新与 adapter 重评 |
| eval 沙箱 | ✅ | `sandbox_humaneval`，`network: "none"`，workspace 只读 |
| bridge 网络 | ✅ | WSL2：Gateway DNAT、DNS/NAT 出网、8 并发 IP、session 隔离与 GC |
| P1 held-out 协议 | ✅（未执行） | 6 训练 / 16 held-out、2 seed、288 episode 预算门禁与协议哈希锁 |
| 真实 CLI 协议冒烟 | ✅ | Claude Code 2.1.248 / Codex 0.146.1 经本地假 Gateway 各完成一次真实请求 |
| P1 seed 42 对照 | ✅（正向但未达双 seed 门槛） | held-out `89.06% → 96.88%`，配对提升 `+7.81pp`，CI `[0, +14.06pp]` |
| 高难迭代任务 | ✅ | Terminal-Bench `deterministic-tarball`；官方解 12/12，base 4×32 turns 后隐藏测试 0/4 |
| 多步训练 + sampler 热切换 | ✅ | `--steps` / `--save-every` / `POST /v1/admin/sampler` |
| Harness recipe | ✅（部分） | `pi` 实跑；Claude/Codex 真实 CLI 经本地假 Gateway 冒烟 |
| Agent Skills | ✅ | `.agent/skills` 注入 Pi / Claude Code / Codex 发现路径 |
| 协议前端 | ✅ | OpenAI Chat / Anthropic Messages / Responses |

### 关键的“未验证”

- **训练是否真的提升能力**：Pi 校准集 base 10/12（83.3%），Go 路径一步
  adapter 8/12（66.7%）；legacy 路径一步 adapter 仍为 83.3%（算术任务
  75% → 50%）。样本只有 8 条、1471 loss token，结果属于噪声级别，
  **不能证明提升，也不能证明退化**。
- Claude Code / Codex 尚未完成“真实任务 + 工具写结果 + 评分”的沙箱端到端。
- `opencode`、`dsh` recipe 未移植。
- 无 seccomp/AppArmor；无 rootless；worker 失联只标记 `stalled`；
  镜像按 digest 扁平存储，无层复用与 GC。

## 3. 里程碑

| 阶段 | 内容 | 规模 | 类型 |
|---|---|---|---|
| P0 | veth/bridge/NAT（任务 #15）✅ | M | 运行时 / 安全 |
| P1 | 训练有效性实验 + 真实 Claude Code/Codex 冒烟 | M | 证据 |
| P2 | seccomp，然后 rootless（任务 #16，拆两步） | L | 加固 |
| P3 | 覆盖与生产化（按需求触发） | 不定 | 扩展 |

P0 已补齐最后一个结构性隔离缺口，因此 P1 现在可以在受控 bridge 网络下
运行真实 harness；P1 决定项目是否值得继续按当前方向投入；P2 在运行时形态
稳定后做，避免加固反复返工。

### P0：veth/bridge/NAT（已完成）

**目标**：新增 `network: "bridge"`，每个 session 一个 netns + veth，
接入宿主 bridge 并 NAT 出网；沙箱不能访问宿主 loopback；session 之间默认
不可互访。保留 `host` 与 `none`。

**实现结果**：采用方案 B。`10.213.0.1:<port>` 通过按 session 限制的
DNAT 转到宿主 `127.0.0.1:<port>`；LaunchPlan 同步改写 OpenAI/Anthropic
Gateway 地址。`harness.network` 已贯通 Python sidecar、Go worker 与 runtime。
WSL2 集成测试覆盖 Gateway、宿主 loopback 阻断、DNS/NAT 出网、8 个并发
session 唯一 IP、session 互访阻断、veth/规则清理和 `trailrig-sandbox gc`。

**候选设计（spike 后定稿）**

- 桥名 `trailrig0`，网关地址 `10.213.0.1/16`；每 session 一条 veth，
  容器侧 `eth0`，宿主侧接入 bridge。
- **IPAM**：state 目录下的分配表加文件锁；失败/超时/崩溃路径都释放；
  启动时清理陈旧 veth、地址与残留规则。测试并发 session 不重复分配。
- **Gateway 可达性**（二选一，WSL spike 决定）：
  - A. sidecar gateway 同时监听 loopback 与 bridge 地址；
  - B. DNAT `10.213.0.1:<port>` → `127.0.0.1:<port>`（需要
    `route_localnet`）。
  优先验证 B；若 NAT 到 loopback 在目标内核上不稳定，改用 A。
  无论哪种，LaunchPlan 里的 `OPENAI_BASE_URL` / `ANTHROPIC_BASE_URL`
  都要指向沙箱可达地址，而不是 `127.0.0.1`。
- **DNS**：从宿主 `/etc/resolv.conf` 生成每 session 的 resolv.conf；
  若宿主使用 `127.0.0.53`（systemd-resolved），读取
  `/run/systemd/resolve/resolv.conf` 的上游地址；仍不可用时明确报错，
  不要静默让 DNS 失败。
- **NAT 与转发**：`iptables-nft`（或 nftables）做子网 MASQUERADE、
  bridge 相关 FORWARD 规则和 MSS clamp；启动时检查依赖，缺失给出可操作
  错误信息。
- **隔离**：bridge 端口隔离，阻止 session 互访；host loopback 不可达；
  默认允许出网，后续再评估 `egress: gateway-only` 策略。
- **清理**：所有返回路径 `defer` 清理；`SIGINT`/超时/worker 崩溃后
  可重复执行；提供 `trailrig-sandbox gc` 清理残留 veth/规则。

**验收**

- `bridge` 沙箱可访问 Gateway 测试端点，也能通过 NAT 访问测试出网服务；
- 无法连接宿主 `127.0.0.1:<port>`；无法访问另一个 session 的 IP；
- DNS 可解析（或按配置明确禁用）；
- 8 个并发 session IP 唯一，结束后无 veth/规则残留；
- `host` / `none` 现有测试不回归；
- Linux 集成测试用 `TRAILRIG_NET_TEST=1` 显式开启，在 WSL root 下通过；
- 文档记录依赖（iproute2/iptables）、权限和已知限制。

### P1：训练有效性实验

**目标**：回答“经过 TrailRig 的训练，真实 harness 是否变强”。

**当前进度**：`configs/pi_humaneval_heldout_v1.json` 已冻结 6 个训练任务、
16 个 held-out 任务、两个 seed、判定门槛和 288 episode 预计预算。
`scripts/run_humaneval_statistical.py` 默认只 dry-run，锁文件会拒绝任务或配置
在预注册后发生变化；真实执行必须显式传 `--execute` 并取得预算批准。
`go-distributed` 已支持 `--seed` 覆盖。详见
[experiments/p1-heldout.md](experiments/p1-heldout.md)。

Claude Code 与 Codex 已用真实 CLI 对接本地确定性 Gateway 完成冒烟，未调用
外部模型；Codex recipe 已改为当前版本验证通过的 Responses 协议。仍未运行
外部模型。

P1 实跑完成了 base 与 seed 42：base 89.06%、adapter 96.88%，配对平均提升
7.81 个百分点。单 seed bootstrap 95% CI 下界为 0，因此未满足预注册的双
seed 显著性门槛；seed 43 在用户确认“已经看到进步”后停止。完整记录见
[p1-run-2026-12-04-partial.md](experiments/p1-run-2026-12-04-partial.md)。

HumanEval 已不能提供足够的持续迭代压力。新增 Terminal-Bench
`deterministic-tarball` hard pilot，并在该任务配置中启用 Pi 的 `bash/edit`
工具。训练流程知识保存在不注入 Harness 的
`.agent/development-skills/trailrig-training-loop/`。新通用奖励
`sandbox_pytest` 在空网络 Go 沙箱中运行隐藏测试；官方参考解 12/12 通过，
端到端评分链路已验证。

**前置**

- 真实 Claude Code / Codex 冒烟：先检测宿主是否已有 CLI；没有则只保留
  plan 级单测，**安装新 CLI 需要用户批准**。
- 固定 Linux + cgroup v2 + Go 沙箱路径，避免 legacy 与 Go 路径混用。

**实验协议（预注册）**

- 任务：在现有校准集基础上扩到可提供统计意义的小规模集合（例如
  6 任务 × 4 轨迹 = 24 episode），并划出固定的 held-out 评测集。
- 训练：`--steps 2–4`，每步保存并热切换；记录每步 rollout 成功率、
  trainable examples、advantage 分布、loss tokens、sequence modes。
- 评测：base 与每个 adapter 在相同 held-out 集上评测；至少 2 个 seed
  或固定 seed 的可重复运行。
- **验收标准**：adapter 在 held-out 整体成功率上相对 base 有超出噪声的
  提升，且没有单任务严重退化；否则进入诊断而不是继续加步数。
- **预算门禁**：当前只批准过小规模 Pi 对照；任何扩大规模的 PyTRIO 运行
  必须先获得用户明确同意。

**若没有提升，优先诊断**

1. 任务是否可学（奖励是否饱和、是否靠猜也能对）；
2. advantage 是否有效（组内方差是否为 0）；
3. 训练序列质量（前缀是否连续、是否大量回退到 per-call）；
4. LoRA rank / learning rate / max sequence tokens；
5. 采样与评测是否同分布。

### P2：seccomp 与 rootless

拆分执行，先 seccomp 后 rootless。

**seccomp**

- 默认允许 + 拒绝高危 syscall：`mount`、`umount2`、`pivot_root`、
  `ptrace`、`process_vm_*`、`bpf`、`perf_event_open`、`userfaultfd`、
  `kexec_*`、`init_module`/`finit_module`/`delete_module`、
  `open_by_handle_at`、`setns`、`unshare`、`swapon`/`swapoff`、
  `reboot`、`iopl`/`ioperm`。
- 先返回 `EPERM`（兼容优先），对明确的高危项再评估 `SECCOMP_RET_KILL`。
- 应用点：init 完成 mounts/pivot 后、启动目标前；若限制到 init 的清理
  路径，改为独立的 re-exec exec 包装器。实现前先确认 Go runtime 与
  Python/Node 不依赖被拒 syscall。
- 验收：沙箱内 `mount`/`unshare` 失败；正常 Pi/Claude Code/Codex 与
  HumanEval grader 不受影响；集成测试覆盖。

**rootless**

- 目标：非 root 用户启动 worker 与沙箱；userns + `userxattr` overlay
  已有基础。
- 需要解决：cgroup 委派（systemd user slice）、镜像缓存属主、动态
  bridge/veth 需要 root 或 rootless 网络方案（slirp4netns/pasta）、
  `newuidmap` 配置。
- 分两步：先 rootless + `host`/`none`，再评估 rootless + `bridge`。
- 若 rootless 网络无法在不引入新依赖的情况下稳定实现，文档明确限制，
  不把它伪装成已完成。

### P3：覆盖与生产化（按需求触发）

- `opencode` / `dsh` recipe：需要按实际版本验证配置格式，不做猜测式实现。
- 分片心跳接管：心跳过期后允许同分片新 worker 接管，仍保持静态归属。
- 镜像层复用与 GC：应对 SWE-Gym 级别镜像体积；当前按 digest 扁平存储。
- 多机部署：共享存储或控制面 artifact 上传。
- Registry 认证、镜像预热、大规模并发与压力测试。

## 4. 质量门禁

每个改动合入前至少通过：

```powershell
go -C go vet ./...
go -C go test ./...
$env:GOOS="linux"; $env:GOARCH="amd64"; go -C go build ./...
PYTHONPATH=src python -m pytest
ruff check .
ruff format --check .
```

Linux 运行时（WSL2 root）：

```bash
TRAILRIG_RUNTIME_TEST=1 TRAILRIG_RUNTIME_TEST_NO_CGROUP=1 \
  go -C go test ./internal/runtime/ -v
TRAILRIG_RUNTIME_TEST=1 TRAILRIG_RUNTIME_TEST_NO_CGROUP=1 \
  TRAILRIG_NET_TEST=1 go -C go test ./internal/runtime/ -run '^TestBridgeNetwork' -v
```

规则：

- 每个功能必须有单元测试；Linux 专属路径用环境变量显式开启集成测试；
- 文档区分“已验证”与“未验证”，不把 plan 级单测写成真实端到端；
- CI 覆盖 Windows 纯逻辑测试与 Linux 交叉编译。

## 5. 风险与回退

| 风险 | 影响 | 缓解 |
|---|---|---|
| DNAT 到 loopback 在目标内核不稳定 | 沙箱访问不到 Gateway | spike 后改用 gateway 监听 bridge 地址（方案 A） |
| 宿主 resolv.conf 指向 127.0.0.53 | 沙箱 DNS 失败 | 读取 systemd-resolved 上游；或明确禁用 DNS |
| session 互访 | 横向污染 | bridge 端口隔离 + 测试 |
| 崩溃残留 veth/iptables | 资源泄漏 | defer 清理 + 启动 GC + `gc` 命令 |
| seccomp 误伤 Node/Python/Go | harness 启动失败 | 默认 EPERM、逐项验证、集成测试 |
| rootless 无法创建 bridge | 功能不可用 | 分阶段，先 rootless + host/none，文档明确限制 |
| PyTRIO 实验成本 | 预算超支 | 预算门禁，先小规模、预注册指标 |
| 真实训练无提升 | 项目方向受质疑 | 预先定义诊断清单，必要时重新评估对比结论 |

## 6. 约束与非目标

- 不把 API Key 写入仓库或发送到聊天；不读取/打印
  `~/.pytrio/config.toml` 内容。
- 未经明确同意不向远端 push。
- 真实 PyTRIO 运行有平台成本；除已批准的小规模对照外，新增实验先征得同意。
- 不擅自安装新的 harness CLI（Claude Code、Codex、opencode、dsh 等）。
- `.wslconfig` 的 `kernelCommandLine = cgroup_no_v1=all` 已获批准，影响所有
  WSL 发行版；备份在 `~/.wslconfig.trailrig-backup`，不重复修改。

## 7. 下一次开工清单

1. 用 `configs/go_counter_bridge.json` 在具备 Python 3.11+ 的 Linux 环境
   完成 Python 编排器、sidecar、Go worker 的 bridge 全链路冒烟。
2. 在 Python 3.11+ Linux 上运行 held-out 脚本 dry-run，核对 Go 二进制和
   Pi/沙箱依赖。
3. 在真实沙箱任务中让 Claude Code / Codex 调用工具写结果并评分；两者的
   CLI 协议冒烟已经完成。
4. 执行预算获批后运行 288 episode 对照，检查每步 reward、advantage、
   loss token 与 sequence mode，并按预注册门槛判定。

对应任务：#15（P0）、#16（P2）、#17（已完成）。
