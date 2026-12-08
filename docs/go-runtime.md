# TrailRig Go 沙箱运行时技术文档

> 状态：M1 完成，M2 的 `host` / `none` / `bridge` 网络、eval 沙箱与 Go 静态分片已接通（Linux），Windows 仅可交叉编译。对应代码：`go/internal/runtime`、`go/internal/image`、`go/cmd/trailrig-sandbox`。
> 定位：用自研 Go 运行时替代 Docker，为每个 harness session 提供隔离的文件系统、进程树和资源限制。

## 1. 设计目标

TrailRig 执行外部 harness（Claude Code、Codex、Pi、自研脚本等）时，需要满足四个条件：

1. **每个 session 一个独立可写文件系统**：同一镜像可并发运行多个 session，互不污染。
2. **不依赖容器 daemon**：镜像拉取、解包、执行、清理全部发生在 worker 进程内。
3. **可预测地回收**：超时、worker 崩溃、harness 派生后台进程都不能留下残留。
4. **自动化接口**：Go worker 可通过结构体调用；Python 侧可通过 `trailrig-sandbox run --spec` 使用同一套实现。

非目标（M1 明确不做）：

- 不可信多租户隔离。当前沙箱面向“可信 harness + 可信任务”，不是公有云级沙箱。
- 细粒度出网策略（当前 `bridge` 只能选择允许全部出网或使用 `none`）。
- seccomp / AppArmor / SELinux 策略。
- 镜像层复用、增量拉取、镜像 GC。
- rootless 模式（worker 需要 root 创建 namespace、挂载 overlay、写 cgroup）。

## 2. 与 Docker 的差异

| 能力 | Docker | TrailRig runtime (M1) |
|---|---|---|
| 镜像拉取 | `docker pull` | `go-containerregistry` + `mutate.Extract`，扁平 rootfs |
| 文件系统隔离 | overlay2 + 容器层 | 每 session 一份 overlayfs，rootfs 为只读 lower |
| 进程隔离 | namespaces + PID 1 | `CLONE_NEWPID` + re-exec init 作为 PID 1 |
| 用户隔离 | 可选 userns | 可选 userns，容器 root 映射到非 root 主机 UID |
| 资源限制 | cgroup v2 | cgroup v2（memory / pids / cpu） |
| 网络 | bridge / host / none | host（默认）、空 namespace（none）或 veth + bridge + NAT |
| 安全加固 | seccomp/AppArmor/caps | 清空 capabilities、`no_new_privs`、rlimit；无 seccomp |
| 生命周期 | daemon 管理 | worker 进程内 `Runtime.Run`，调用返回即清理 |
| 镜像存储 | 分层 + 引用 | 按 digest 扁平存储，无 GC |

## 3. 代码结构

```text
go/
├── cmd/
│   ├── trailrig-sandbox/       # pull / import / run CLI
│   └── trailrig-worker/        # 调用 runtime 的静态分片 worker
└── internal/
    ├── image/
    │   ├── store.go            # 拉取、digest 缓存、原子发布、import
    │   ├── extract.go          # 安全 tar 解包（whiteout、路径校验）
    │   └── *_test.go
    └── runtime/
        ├── spec.go             # Spec / Mount / Limits / Result 契约
        ├── runtime_linux.go    # Runtime.New、Run、session 目录、overlay、执行
        ├── init_linux.go       # re-exec init：mount、pivot_root、信号转发、回收
        ├── cgroup_linux.go     # cgroup v2 创建、限额、kill、OOM 探测
        ├── util.go             # 路径校验、PATH 解析、截断输出缓冲
        ├── runtime_other.go    # 非 Linux 桩：New 返回 ErrUnsupported
        └── runtime_linux_test.go
```

依赖：

- `github.com/google/go-containerregistry`：镜像拉取与扁平化。
- `golang.org/x/sys/unix`：mount、pivot_root、capset、rlimit。
- 标准库 `os/exec`、`syscall.SysProcAttr`：namespace 与 uid map。

## 4. 生命周期

一次 `Runtime.Run(ctx, spec)` 的完整时序：

```text
caller
  │
  ├─ spec.validate() + applyDefaults()
  ├─ 解析 rootfs：image → image store pull；或直接使用 RootFS
  ├─ 创建 sessionDir/{upper,work,merged}
  │    └─ userns 模式下 chown 给 runUID/runGID
  ├─ 注入 Files 到 upper/；创建 WorkDir 目录
  ├─ 追加 Workspace bind mount（source=host workspace, target=/workspace）
  ├─ 写 init.json
  │
  ├─ exec 自身 + "__trailrig_init"（namespace clone, Pdeathsig=SIGKILL）
  │     └─ init 阻塞等待 fd3 的 1 字节“放行”信号
  ├─ 创建 cgroup，把 init PID 写入 cgroup.procs
  ├─ 向 fd3 写 1 放行
  │
  │    init:
  │     ├─ mount("", "/", MS_REC|MS_PRIVATE)
  │     ├─ mount overlay(lower=rootfs, upper, work) → merged
  │     ├─ bind mounts（Workspace、plan 指定的工具/配置目录）
  │     ├─ mount fresh /proc；创建最小 /dev、devpts、/dev/shm
  │     ├─ sethostname(session id)
  │     ├─ pivot_root(merged)；卸载并删除 /.pivot；chdir WorkDir
  │     ├─ 通过 fd4 写 "READY"（或 "ERROR ..."）
  │     └─ 启动目标命令（Setpgid），转发 SIGTERM/INT/HUP/QUIT
  │
  ├─ 等待 READY 或超时（同一 ctx 覆盖 setup 与执行）
  ├─ 等待目标进程退出或超时
  │     └─ 超时：cgroup.kill + kill(init pid)，init 作为 PID 1 死亡时内核清空 PID namespace
  ├─ 收集 stdout/stderr（每流限长）、exit code、timed_out、oom_killed
  └─ 删除 sessionDir（KeepSession=true 时保留并回传路径）、删除 cgroup
```

关键设计点：

- **先入 cgroup 再放行**。init 在 `clone` 后立即阻塞，父进程先完成 `cgroup.procs` 写入，再写控制字节。这样 setup 阶段和 harness 本身都不会逃出限额。
- **setup 也受超时约束**。`Run` 的 ctx 从开始等待 READY 时就生效，mount 卡住同样会触发清理。
- **init 是 PID 1**。目标进程退出后 init 返回，PID namespace 内的其他进程由内核清理；worker 死亡时 `Pdeathsig=SIGKILL` 会杀掉 init，进而清空整个沙箱。

## 5. 对外契约

### 5.1 Spec

```go
type Spec struct {
    Name           string            // session 名称，用于 cgroup/hostname
    Image          string            // 镜像引用；与 RootFS 二选一
    RootFS         string            // 已解包的绝对路径；为空则拉取 Image
    Command        []string          // 必填，容器内绝对路径或 PATH 内命令
    Env            map[string]string
    WorkDir        string            // 容器内绝对路径，默认 /workspace
    Workspace      string            // 宿主机绝对路径，bind 到 /workspace
    Mounts         []Mount           // 额外的宿主机 bind mount
    Files          map[string]string // 容器绝对路径 → 文本内容，写入 overlay upper
    TimeoutSeconds int               // 默认 1800
    Limits         Limits            // cgroup v2 限额
    Network        string            // "host"（默认）、"none" 或 "bridge"
    KeepSession    bool              // 保留 sessionDir 供调试
}

type Mount struct {
    Source   string // 宿主机绝对路径
    Target   string // 容器绝对路径
    ReadOnly bool   // JSON 同时接受 "readonly" 与 LaunchPlan 的 "read_only"
}

type Limits struct {
    MemoryBytes int64 // 默认 2 GiB
    Pids        int   // 默认 256
    CPUQuota    int64 // 默认 200000
    CPUPeriod   int64 // 默认 100000
}
```

校验规则：

- `Command` 非空，`Image` 与 `RootFS` 至少一个，`RootFS`/`Workspace`/`Mount.Source` 必须绝对。
- `Mount.Target`、`WorkDir`、`Files` 的 key 必须是绝对容器路径；`/` 不能作为文件或挂载目标。
- `Network` 只能为空、`"host"`、`"none"` 或 `"bridge"`；其他值在校验阶段报错。
- `Mount` 解码同时接受 `"readonly"`（运行时空契约）和 `"read_only"`（Python
  LaunchPlan / eval spec 的拼写）；两者都映射到 `ReadOnly`，避免只读挂载
  被静默当成可写。
- `WorkDir` 允许为空，校验后再套用默认值 `/workspace`。

### 5.2 Result

```go
type Result struct {
    ExitCode   int    // 超时或运行时失败为 -1；被信号杀死为 128+signal
    TimedOut   bool
    OOMKilled  bool   // 读取 memory.events 的 oom_kill 计数
    Stdout     string // 每流默认上限 1 MiB，末尾追加截断标记
    Stderr     string
    DurationMS int64
    SessionDir string // 仅 KeepSession=true 时填充
}
```

非零 exit code 和 timeout 是 **目标失败**，`Run` 返回 `nil` error，由上层评分决定是否算基础设施失败；mount/init/namespace 等错误才返回 error。

### 5.3 入口

```go
func New(options Options) (*Runtime, error)
func (r *Runtime) Run(ctx context.Context, spec Spec) (Result, error)
func (r *Runtime) Images() *image.Store
func MaybeRunInit() bool   // 每个会调用 Run 的二进制必须在 main 第一行调用
```

`New` 在非 Linux 上返回 `ErrUnsupported`；`MaybeRunInit` 在非 Linux 上恒为 false。因此 `trailrig-worker` 可以在 Windows 上编译，真正的执行只在 Linux 上可用。

### 5.4 网络模式

`Spec.Network` 支持三个值：

- `"host"`（默认）：与宿主共享网络命名空间。harness 需要访问本机 Python
  sidecar 网关（`127.0.0.1`）时使用。
- `"none"`：`CLONE_NEWNET` 创建空网络命名空间，只有未启用的 loopback，
  sandbox 内的进程不能访问宿主或互联网。用于 eval 沙箱。
- `"bridge"`：每个 session 获得独立网络命名空间、veth 与 `10.213.0.0/16`
  子网地址。宿主管理 bridge `trailrig0`，通过 NAT 允许出网；bridge 端口
  开启 isolation，session 之间不能互访。Gateway URL 在 LaunchPlan 中从
  `127.0.0.1` 改写为 `10.213.0.1`，宿主用按 session 限制的 DNAT 转到本机
  loopback。

网络通过 `exec` 的 clone flags 设置，init 与目标进程共享同一网络命名空间。
`bridge` 的 veth 在 init 已进入新网络命名空间后由父进程创建并移入，Peer 名
随后由 init 改为 `eth0`。父进程在放行 init 前完成 bridge、地址与防火墙规则
配置，避免 harness 在部分配置状态下启动。

bridge 依赖：

- `iproute2` 的 `ip` 与 `bridge`；
- `iptables-nft`（优先）或 `iptables`；
- 可写的 `/proc/sys/net/ipv4/ip_forward` 与
  `/proc/sys/net/ipv4/conf/trailrig0/route_localnet`。

IPv4 分配记录在 `<state-dir>/network/leases.json`，跨进程用 `flock` 串行化。
记录包含 owner PID、地址和宿主 veth；崩溃 worker 的陈旧记录会在下一次分配
或 GC 时删除。DNS 从宿主 `/run/systemd/resolve/resolv.conf` 或
`/etc/resolv.conf` 读取并过滤 loopback nameserver，再以只读文件挂到 session
的 `/etc/resolv.conf`；找不到可用上游时直接报错。

## 6. 文件系统

### 6.1 overlayfs

```text
lowerdir = <state>/images/<digest>/rootfs   只读镜像
upperdir = <state>/runtime-sessions/<session>/upper
workdir  = <state>/runtime-sessions/<session>/work
merged   = <state>/runtime-sessions/<session>/merged
```

- 所有写操作落在 upper，`Run` 结束后删除整个 session 目录。
- upper/work/merged 位于同一父目录，满足 overlay “同文件系统”要求。
- userns 模式下先挂载普通 overlay。若失败则追加 `userxattr` 重试；这是 Linux ≥ 5.11 的非特权 overlay 要求。
- **state dir 不能包含 `,` 或 `:`**：overlay 挂载参数用这两个字符分隔，`New` 会直接拒绝。

### 6.2 注入文件与 WorkDir

- `Files` 在挂载前写入 upper，权限 0644；目标是绝对容器路径，必须经过 `containerPath` 规范化，不允许 `..` 越界。
- `WorkDir` 可能不存在于裸 rootfs，`Run` 会在 upper 中逐级创建，并（userns 模式）chown 整条目录链。否则 init `chdir` 会失败。
- `/workspace` 是 bind mount，**会遮住 upper 中同名路径**。因此 worker 会把计划中 `/workspace/...` 的文件直接写到宿主机 workspace，而不是走 overlay 注入。

### 6.3 挂载顺序

1. `mount("", "/", MS_REC|MS_PRIVATE)`：防止 mount 事件传播回宿主机。
2. overlay。
3. Spec 中显式 Mounts：目录或文件目标自动创建；bind 后按需 `MS_REMOUNT|MS_RDONLY`。
4. `/proc`：全新 procfs（`nosuid,noexec,nodev`），容器内看到的是自己的 PID namespace。
5. `/dev`：bind 宿主 `/dev/{null,zero,full,random,urandom,tty}`；`/dev/pts` 新 devpts；`/dev/shm` 独立 tmpfs（64 MiB）。
6. `sethostname`（session id，截断 63 字节）。
7. `pivot_root(merged, merged/.pivot)`，卸载旧根，`chdir(WorkDir)`。

### 6.4 安全注意事项

- `Files` 与 `Mounts` 来自 LaunchPlan（Python sidecar），运行时 **信任** 调用方，不做“是否在允许列表内”的判断。信任边界在 worker/sidecar，不在 runtime。
- 挂载源可以是任意宿主路径。计划生成方必须自己限制，否则等价于把宿主目录交给 harness。
- `/workspace` 在 userns 模式下 chown 给 runUID，harness 才能写；宿主属主会变化，这是当前设计的有意取舍。

## 7. 用户命名空间与权限

### 7.1 映射

开启 `--userns` 时：

- `CLONE_NEWUSER`，UID/GID 各只映射一项：容器 0 → 宿主 `runUID/runGID`，size 1。
- `runUID/runGID` 为 0 时默认 65534（nobody）。
- `GidMappingsEnableSetgroups=false`。
- init 进程通过 `Credential{Uid:0, Gid:0}` 以容器 uid 0 启动；在宿主机上它是 runUID。

只映射 uid 0 的后果：

- 镜像中其他属主的文件在容器内显示为 overflow uid；镜像 store 在 userns 模式下会把解包结果整体 chown 到 runUID，使所有文件表现为 root 所有。
- 宿主 root（kuid 0）在 namespace 内 **未映射**。因此 init 不能用宿主 root 身份读 0700 的目录，也不能执行权限过紧的二进制。测试时必须把 state/workspace 放在可穿越目录，init 可执行文件也必须对 runUID 可读可执行。
- upper/work/merged/workspace/init.json 都会被 chown 给 runUID，否则容器内 root 无法写入。

### 7.2 目标进程的权限

setup 完成后、启动 harness 前，init 调用 `dropPrivileges()`：

1. 清空 ambient capabilities。
2. 从 `/proc/sys/kernel/cap_last_cap` 读取上限，逐项 `PR_CAPBSET_DROP`。
3. `capset` 清空 effective/permitted/inheritable。
4. 设置 `PR_SET_NO_NEW_PRIVS`。
5. `RLIMIT_CORE=0`、`RLIMIT_NOFILE=4096`。

因此：

- userns 模式下 harness 是容器 root（宿主非 root），但没有任何 capability。
- 非 userns 模式下 harness 仍是宿主 root（uid 0），只是 capability 被清空、不能提权。**这是 M1 最大的安全缺口，默认 CLI 不启 userns，仅在不运行不可信代码时使用。**

## 8. cgroup v2

### 8.1 布局

```text
/sys/fs/cgroup/cgroup.controllers          必须存在
/sys/fs/cgroup/trailrig/                   运行时根
/sys/fs/cgroup/trailrig/<session>/
    cgroup.procs
    memory.max      = Limits.MemoryBytes
    memory.swap.max = 0
    memory.oom.group = 1
    pids.max        = Limits.Pids
    cpu.max         = "<CPUQuota> <CPUPeriod>"
    memory.events（读取 oom_kill）
```

`enableControllers` 会尽力向根 cgroup 和 `trailrig` 的 `cgroup.subtree_control` 写入 `+memory`、`+pids`、`+cpu`；繁忙的根 cgroup 可能拒绝，真正的权限/控制器错误会在创建子组时暴露。

**只设置 `memory.max` 不是硬限额。** 宿主机启用 swap 时（WSL2 默认有 swap），
内核会先把页面换出而不是触发 OOM killer：实测 64 MB 限额下分配 512 MB，
`memory.current` 精确停在 67108864，`memory.events` 仍是 `oom_kill 0`。
因此有内存限额时运行时同时写 `memory.swap.max=0`，并用
`memory.oom.group=1` 杀掉整个沙箱而不是单个进程。`memory.swap.max`
不存在时跳过（旧内核）；此时限额可能被 swap 绕过，需要接受该降级。

### 8.2 回收

- `Kill()` 优先写 `cgroup.kill=1`（Linux ≥ 5.14），等待 2 秒。
- 不可用时退化为枚举 `cgroup.procs` 并 `SIGKILL`，最多 2 秒。
- `Remove()` 先杀残留进程，再删除目录；遇到 `EBUSY` 重试 2 秒。
- 父进程的超时路径同时调用 `cgroup.Kill` 和 `kill(init PID)`：即使 cgroup 控制器不可用，PID 1 死亡也会清空 PID namespace。

### 8.3 测试替身

`Runtime.newLimiter` 是包内可替换函数。集成测试在 `TRAILRIG_RUNTIME_TEST_NO_CGROUP=1` 时注入 no-op limiter，只验证 namespace、overlay、挂载、pivot_root 和清理；**此时 CPU/内存/PID 限额没有被验证**。生产路径始终使用真实 cgroup。

## 9. 镜像仓库

### 9.1 拉取流程

```text
Pull(reference)
  ├─ name.ParseReference(WeakValidation)
  ├─ 查本地 mirror 映射（按 reference 哈希）
  ├─ 若 reference 本身是 digest，直接查 digest 缓存
  ├─ remote.Image(...) → Digest()
  ├─ 若 digest 已缓存，直接返回
  ├─ 加互斥锁（进程内）
  ├─ mutate.Extract(image) → 已处理 whiteout 的单一 tar 流
  ├─ 解包到 <state>/tmp/pull-*/rootfs
  ├─ 写入 manifest.json
  └─ os.Rename(tmp, <state>/images/<safe-digest>)  原子发布
```

- 缓存键是 **digest**；同一镜像不同 tag 指向同一目录。
- 跨进程并发发布用 `os.Rename`；若目标已存在且完整则复用，不完整则报错。
- `Import(ctx, ref, rootfs)` 用 `sha256("local\x00"+ref)` 的前 16 字节生成 `local-...` 合成 digest，拷贝树后发布；重复 import 同一 reference 是 no-op。
- 没有 GC：删除镜像需要手动清理 `<state>/images` 与 `<state>/mirrors`。

### 9.2 tar 解包安全

`ExtractTar` 的目标是“镜像内容不能逃出 rootfs”：

- 拒绝绝对路径、反斜杠、Windows 盘符、`..` 逃逸。
- 逐级创建目录时拒绝穿过 symlink。
- 硬链接目标必须在 rootfs 内。
- 丢弃 setuid/setgid，保留 sticky。
- 跳过 device/FIFO 节点；`/dev` 由 runtime 提供。
- 识别 `.wh.` whiteout 并跳过（`mutate.Extract` 已处理大部分，此处兜底）。

## 10. 状态目录布局

```text
<state-dir>/
├── images/
│   └── <digest 中 : / 替换为 - _>/
│       ├── rootfs/
│       └── manifest.json
├── mirrors/
│   └── <sha256(reference)>.json
├── network/
│   ├── leases.json
│   └── leases.lock
├── tmp/
│   ├── pull-*/
│   └── import-*/
└── runtime-sessions/
    └── <name>-<16 hex>/
        ├── upper/
        ├── work/
        ├── merged/
        └── init.json
```

worker 的输出目录另有一套布局（不在 state dir）：

```text
<output-dir>/<experiment>/<episode>/
├── workspace/          # bind 到容器 /workspace
├── rootfs/             # 计划无 image 时的空 rootfs
├── stdout.log
└── stderr.log
```

## 11. CLI

`trailrig-sandbox` 必须放在 PATH 或指定绝对路径运行；非 Linux 上 `run` 会返回 unsupported。

### 11.1 拉取镜像

```bash
trailrig-sandbox pull --state-dir ~/.trailrig python:3.12-slim
```

### 11.2 导入本地 rootfs

```bash
trailrig-sandbox import \
  --state-dir ~/.trailrig \
  --ref trailrig-pi:local \
  --rootfs /opt/trailrig/rootfs
```

### 11.3 执行

```bash
cat > /tmp/spec.json <<'EOF'
{
  "name": "smoke",
  "rootfs": "/tmp/empty-rootfs",
  "command": ["/bin/sh", "-c", "echo hello; id -u"],
  "workspace": "/tmp/trailrig-workspace",
  "mounts": [
    {"source": "/bin", "target": "/bin", "readonly": true},
    {"source": "/usr", "target": "/usr", "readonly": true},
    {"source": "/lib", "target": "/lib", "readonly": true},
    {"source": "/lib64", "target": "/lib64", "readonly": true}
  ],
  "timeout_seconds": 30,
  "limits": {"memory_bytes": 268435456, "pids": 64}
}
EOF

sudo trailrig-sandbox run --spec /tmp/spec.json
```

输出为 `runtime.Result` JSON，退出码为 `Run` 的 error 状态（目标非零退出不算 CLI 失败）。

常用 flag：

| flag | 默认 | 说明 |
|---|---|---|
| `--state-dir` | `~/.trailrig` | 镜像缓存与 session 目录 |
| `--userns` | false | 启用用户命名空间 |
| `--run-uid/--run-gid` | 0（userns 下自动 65534） | 容器 root 映射的宿主身份 |
| `--cgroup-root` | `/sys/fs/cgroup` | cgroup v2 挂载点 |
| `--output-limit` | 1 MiB | 每个输出流保留的字节数 |
| `--bridge-name` | `trailrig0` | `bridge` 网络使用的宿主 bridge |
| `--bridge-cidr` | `10.213.0.0/16` | bridge session 的 IPv4 地址池 |

清理空闲 bridge 和崩溃 session 留下的 veth / NAT 规则：

```bash
sudo trailrig-sandbox gc --state-dir ~/.trailrig
```

GC 只有在地址租约表中没有存活 worker 时才删除 `trailrig0` 与全局 NAT /
FORWARD 规则；每个 session 的 Gateway DNAT 与 INPUT 规则在 session 返回时
立即删除。

### 11.4 eval 沙箱（不依赖 Docker 的评分器）

`src/trailrig/external/sandbox_eval.py` 通过 `trailrig-sandbox run --spec -`
把评分器放进同一运行时：

```text
reward.kind = "sandbox_humaneval"
  ├─ 定位 trailrig-sandbox（配置 / TRAILRIG_SANDBOX_BIN / PATH / go/bin）
  ├─ 生成 grader（只读 /workspace 内的 solution.py，容器路径 /workspace/solution.py）
  ├─ spec：空 rootfs + 只读 host toolchain + 只读 workspace + 私有可写 /tmp
  │        network = "none"、memory_bytes 默认 512 MiB、pids/cpu 限额
  ├─ stdout JSON → CompletedProcess / TimeoutExpired / OSError
  └─ 非零退出码只代表答案错误，不升级为基础设施失败
```

构建（宿主交叉编译即可）：

```bash
GOOS=linux GOARCH=amd64 go -C go build -o bin/trailrig-sandbox ./cmd/trailrig-sandbox
```

示例配置：`configs/pi_humaneval_sandbox.json`（Pi recipe + `sandbox_humaneval`）。
在 WSL 中以 root 运行 `go/wsl-sandbox-check.sh` 验证：`network: "none"` 无法连接
宿主监听端口、`host` 可以、`/workspace` 写入被拒绝、HumanEval 正确解通过而错误解失败。

## 12. Worker 集成

`trailrig-worker` 的执行链：

```text
claim episode（静态分片）
  → POST agent /v1/sessions        # 获得 LaunchPlan
  → 准备 workspace、fixture、注入文件
  → runtime.Run(spec)
  → 删除 episode 私有 tmp（node/cache 等运行期文件）
  → 读取 workspace/<result_file>
  → POST agent /v1/sessions/{id}/finish   # HarnessRun + reward + run.json
  → complete episode（控制面只存 reward/result_path/error）
```

LaunchPlan 到 Spec 的映射：

| LaunchPlan | Spec |
|---|---|
| `Image` | `Spec.Image`（非空时由镜像 store 拉取） |
| 空 `Image` | worker 创建 `<episode>/rootfs`，使用 host-toolchain 模式 |
| `Command` / `Env` / `WorkDir` | 同名映射 |
| `Mounts` | `Spec.Mounts` |
| `Files` | `/workspace/...` 直接写宿主 workspace；其余注入 overlay |
| `ResultFile` | worker 读取 `workspace/<relative>`，要求相对路径 |
| `TimeoutSeconds` | `Spec.TimeoutSeconds`，外层再留 2 分钟宽限 |
| `Limits` | `Spec.Limits` |
| `Network` | `Spec.Network` |

**host-toolchain 模式**（M1 用于在没有镜像、没有 Docker 的环境跑 Counter）：

- 空 rootfs 作为 lower。
- 只读 bind 宿主 `/bin`、`/sbin`、`/usr`、`/lib`、`/lib64`、`/lib32`、`/etc`、项目根目录，以及 Python 解释器/venv 所需路径。
- 这样可以在沙箱里运行宿主 Python，并通过 host network 访问 `127.0.0.1` 上的 Python sidecar 网关。

> 注意：host-toolchain 模式把宿主工具链暴露给 harness，只适合可信任务和本地冒烟测试。

### 12.1 端到端：`trailrig go-distributed`

Python 编排器负责图之外的进程生命周期，Go 只负责派发与执行：

```text
trailrig go-distributed
  ├─ 构建/定位 Go 二进制（trailrigd、trailrig-worker）
  ├─ 启动 trailrigd（SQLite 控制面）
  ├─ 每个分片启动 trailrig agent + trailrig-worker
  │     worker 以 --shard-index i --shard-count N 注册
  ├─ 每个训练步重复（--steps）：
  │   ├─ 把上一步保存的 sampler 权重推送到 sidecar（步数 > 1）
  │   ├─ 提交实验；控制面按 fnv1a(task_id)%N 展开 episode
  │   ├─ 等待实验 terminal（worker 失联 → 分片 stalled）
  │   ├─ 读取每个 episode 的 run.json → HarnessRun.from_dict
  │   └─ HarnessGRPOTrainer（可选 vocab_size 过滤）→ PyTRIO 更新
  └─ 写 <run>/go-distributed/summary.json
```

最小离线冒烟（scripted backend，不训练）：

```bash
python -m trailrig go-distributed --config configs/go_counter.json \
  --workers 2 --max-tasks 2 --split train --no-train
```

使用隔离 bridge 网络运行同一冒烟：

```bash
python -m trailrig go-distributed --config configs/go_counter_bridge.json \
  --workers 2 --max-tasks 2 --split train --no-train
```

`harness.network` 可选 `host`、`none`、`bridge`。普通联网 harness 使用
`host`；不需要联网的评分器使用 `none`；需要隔离但必须访问模型 Gateway 的
harness 使用 `bridge`。sidecar 会把 Gateway URL 改写为
`http://10.213.0.1:<port>`，Go worker 负责 session 级 DNAT。

`configs/go_counter.json` 使用 host-toolchain 模式（无 `container_image`）
运行 Counter harness，因此只需 Linux + Go + 本仓库 Python 环境，不需要
Docker 或镜像。
训练路径要求 `backend.kind=pytrio`；`--model-path` 只允许与 `--no-train`
同时使用。多步训练在同一个进程内持有唯一的 LoRA TrainingClient，每一步
按需保存 sampler 权重并推送给所有 sidecar，不从已有 checkpoint 续训。

验收时检查：

1. `<run>/go-distributed/summary.json` 中每个 episode 的 `shard_index` 与
   `fnv1a(task_id) % shard_count` 一致，且同一 task 的所有 sample 同片。
2. `<run>/go-distributed/harness_runs.jsonl` 能被 `HarnessRun.from_dict`
   无损读回，`harness_runs/index.json` 提供轻量查找记录；基础设施失败仍是
   `-1.0` 且不进入训练。
3. 开启训练时 `training/batch.json` 记录 `dropped_out_of_vocab_runs` 与
   `sequence_modes`、`sequence_fallback_reasons`，summary 写出 checkpoint 路径。
4. 无 Docker CLI/daemon 参与；worker 日志在
   `<run>/go-distributed/workers/<shard>/`，episode 完成后私有 `tmp/` 不再残留。

Windows 上只能构建 Go 二进制，运行时会在 `runtime.New` 处返回 unsupported；
端到端命令必须在 Linux（或 WSL2）执行。

### 12.2 多步训练与 sampler 热切换

`--steps N` 让同一组 sidecar/worker 连续做 N 轮“采样 → 评分 → GRPO 更新”，
中间不重启进程。每轮仍是一个独立 experiment，实验 ID 与结果路径分开记录。

```bash
python -m trailrig go-distributed --config configs/pi_go_calibrate.json \
  --workers 2 --steps 3 --save-every 1 --run-name pi-go-multistep
```

流程与契约：

1. sidecar 启动时按配置创建采样 backend（训练时是 base model）。
2. 第 1 步正常采样；训练后用
   `training_client.save_weights_for_sampler(name=...-step-N)` 保存权重。
3. 第 2 步开始前，编排器调用每个 sidecar 的
   `POST /v1/admin/sampler {"model_path": "trio://..."}`；sidecar 用该
   checkpoint 重建 `PyTriOSamplingBackend` 并原子替换 gateway 的 backend。
   `{"model_path": null}` 会回到 base model。
4. 只有在 `step % save_every == 0` 或最后一步才保存并推送权重；中间的更新
   累积在同一个 TrainingClient 里，不额外产生 checkpoint。
5. 交换只发生在 experiment 之间，不打断进行中的 session（前缀 memo 不跨模型
   版本复用）。

产物：

```text
<run>/go-distributed/
├── summary.json              # 顶层汇总：steps、checkpoints、step_summaries
├── steps/0001/               # 每步的 rollout 与训练样本
│   ├── summary.json
│   └── training/{batch.json,examples.jsonl,summary.json}
├── steps/0002/
└── ...
```

单步运行（`--steps 1`）保持 M1 的目录布局（`harness_runs/`、`training/`
直接位于 `go-distributed/` 下），summary 顶层字段兼容旧格式，并新增
`steps`、`checkpoints`、`step_summaries`、`sampler_model_path`。

### 12.3 Harness recipe

`harness.recipe` 让 sidecar 在生成 LaunchPlan 时补齐与具体 Agent 相关的
环境变量、只读工具挂载和按 session 生成的配置文件；任务指令、结果文件和
奖励仍由配置与 reward 负责。当前支持：

| recipe | 需要的 CLI | 注入内容 |
|---|---|---|
| `pi` | Pi 1.5.2 bundle（`.tools/pi`） | `PI_OFFLINE=1`、`PI_TELEMETRY=0`，Node 目录只读挂载 |
| `claude_code` | `claude` 在 PATH | `CLAUDE_CONFIG_DIR=/workspace/.trailrig/claude`、生成 `settings.json`、关闭自动更新/遥测/错误上报，CLI 目录只读挂载 |
| `codex` | `codex` 在 PATH | `CODEX_HOME=/workspace/.trailrig/codex`、生成 `config.toml`，以 Gateway 作为 `trailrig` provider |

三个 recipe 目前都只支持 host-toolchain 模式：它们从宿主定位并只读挂载
CLI，镜像模式下直接报错，而不是猜测镜像内 CLI 的位置。

网关接入方式各不相同：

- **Pi**：OpenAI Chat Completions。**Codex**：OpenAI Responses。Codex 的
  provider 配置为 `base_url = "<gateway.base_url>"`、`wire_api = "responses"`，并用
  `env_key = "TRAILRIG_SESSION_ID"` 读取 session id 作为 API Key，
  因此每个请求都能追溯到正确的 session。
- **Claude Code**：Anthropic Messages。plan 已注入
  `ANTHROPIC_BASE_URL=<gateway.root_url>`、`ANTHROPIC_API_KEY=<session_id>`
  （Anthropic 客户端无法加自定义头，sidecar 接受 session id 作为凭据）。

Claude Code 生成的 `settings.json`：

```json
{
  "permissions": {"defaultMode": "acceptEdits"},
  "includeCoAuthoredBy": false,
  "enableAllProjectMcpServers": false
}
```

Codex 生成的 `config.toml`（`base_url` 为实际 sidecar 地址）：

```toml
model = "<config.model>"
model_provider = "trailrig"
approval_policy = "never"
sandbox_mode = "danger-full-access"

[model_providers.trailrig]
name = "TrailRig"
base_url = "http://127.0.0.1:<port>/v1"
env_key = "TRAILRIG_SESSION_ID"
wire_api = "responses"
```

配置示例（命令与结果解析由具体任务提供；`/bin/sh` 已在 host-toolchain
模式挂载）：

```json
{
  "harness": {
    "name": "claude-code",
    "recipe": "claude_code",
    "command": ["/bin/sh", "-c", "claude -p \"$TRAILRIG_TASK_INSTRUCTION\" --output-format json > trailrig_result.json"],
    "result_file": "trailrig_result.json",
    "timeout_seconds": 600
  }
}
```

注意：recipe 只保证 CLI 能在沙箱里启动并通过 Gateway 请求模型；不同版本
CLI 的参数与输出格式仍需按实际安装版本验证。仓库的自动化测试用假 CLI
验证 plan 合并与报错路径。另外已用 Claude Code 2.1.248、Codex 0.146.1
对本地假 Gateway 做真实二进制冒烟，但尚未完成带工具调用和评分的沙箱任务。

#### Agent Skills

仓库根目录 `.agent/skills/<name>/SKILL.md` 下的 Agent Skills 会在启用
recipe 时随 LaunchPlan 注入每个 session（`src/trailrig/agent/skills.py`）：

| Harness | 注入路径 |
|---|---|
| Pi | `/workspace/.agents/skills/`（项目级发现） |
| Claude Code | `/workspace/.trailrig/claude/skills/` |
| Codex | `/workspace/.trailrig/codex-home/.agents/skills/`（recipe 把 `HOME` 指向该目录） |

注入走 LaunchPlan `Files`，由 Go worker 在 bind mount 前写入宿主 workspace，
运行时无需改动。`SKILL.md` 必须有 `name`、`description` frontmatter，且
`name` 与目录名一致；格式错误会让 session 直接失败，而不是静默跳过。
内置 `trailrig-task` skill 说明任务输入（`TRAILRIG_TASK_*`）、workspace
约定和结果文件写法。Skill 文件会进入每个沙箱，不要放密钥。

## 13. 系统要求与平台支持

| 项 | 要求 |
|---|---|
| OS | Linux（worker 与 runtime） |
| 权限 | root（创建 namespace、挂载、写 cgroup） |
| 内核 | 建议 ≥ 5.14（`cgroup.kill`）；userns + overlay 需 ≥ 5.11 |
| cgroup | v2 统一层级（`/sys/fs/cgroup/cgroup.controllers` 存在） |
| 文件系统 | overlayfs、procfs、devpts、tmpfs |
| bridge 网络 | iproute2（`ip`、`bridge`）、iptables-nft 或 iptables、IPv4 forwarding |
| 可选 | 用户命名空间；`/dev/{null,zero,full,random,urandom,tty}` |
| 构建 | Go 1.24（`GOTOOLCHAIN=local` 可用） |

Windows：只能构建和运行控制面、镜像 store 的纯逻辑测试；`runtime.New` 返回 `ErrUnsupported`。

WSL2：可作为本地 Linux 验证环境，但有已知限制：

- WSL 可能以 hybrid 模式启动，v1 控制器占用导致 cgroup v2 无法分配控制器。
  在 `%UserProfile%\.wslconfig` 的 `[wsl2]` 下加入
  `kernelCommandLine = cgroup_no_v1=all` 并执行 `wsl --shutdown` 可切换到统一层级；
  这会修改共享配置并终止所有 WSL 发行版，必须先获得用户明确同意。
  切换后 `cgroup.controllers` 应列出 `memory pids`。
- 未启用 userns 时，overlay 在 WSL 上通常可用；启用 userns 时依赖内核 overlayfs `userxattr` 支持。
- 当前仓库的验证使用了一个临时导入的 Ubuntu 22.04 发行版（`trailrig-test`）；这是环境准备，不是运行时要求。

## 14. 测试与验证

### 14.1 任意平台

```powershell
$env:GOTOOLCHAIN="local"
go -C go fmt ./...
go -C go vet ./...
go -C go test ./...
$env:GOOS="linux"; $env:GOARCH="amd64"; go -C go build ./...
Remove-Item Env:GOOS; Remove-Item Env:GOARCH
```

Windows 上会运行 `spec`/`util`/`image` 的纯逻辑测试；Linux 集成测试会 skip。
CI 的 `go` job 执行同一组检查加 Linux 交叉编译；`go-runtime` job 在 Ubuntu
root 下用 `TRAILRIG_RUNTIME_TEST_NO_CGROUP=1` 运行不依赖 cgroup 限额的集成测试。

### 14.2 Linux 集成测试

```bash
cd go
sudo env TRAILRIG_RUNTIME_TEST=1 go test ./internal/runtime/ -v
sudo go test ./internal/image/ -v
```

覆盖内容：

- overlay + bind mount + 注入文件 + `/workspace` 写入可见。
- 非零退出码、超时杀死（1 秒内启动、15 秒内结束）。
- 内存硬限额：64 MB `memory.max` 下分配 512 MB 的进程被 OOM 杀死
  （`OOMKilled` 为 true 或退出码 137）。
- userns：容器内 `id -u` 为 0，workspace 文件属主为 65534。
- 清理：session 目录、cgroup、mount 不残留。

无 cgroup v2 的环境（仅验证 namespace 与文件系统）：

```bash
sudo env TRAILRIG_RUNTIME_TEST=1 TRAILRIG_RUNTIME_TEST_NO_CGROUP=1 \
  go test ./internal/runtime/ -v

sudo env TRAILRIG_RUNTIME_TEST=1 TRAILRIG_RUNTIME_TEST_NO_CGROUP=1 \
  TRAILRIG_NET_TEST=1 go test ./internal/runtime/ -run '^TestBridgeNetwork' -v

# 额外要求 pypi.org:443 可达，验证 DNS + MASQUERADE 出网
sudo env TRAILRIG_RUNTIME_TEST=1 TRAILRIG_RUNTIME_TEST_NO_CGROUP=1 \
  TRAILRIG_NET_TEST=1 TRAILRIG_NET_OUTBOUND_TEST=1 \
  go test ./internal/runtime/ -run '^TestBridgeNetworkOutboundAndDNS$' -v
```

此时不验证 memory/pids/cpu 限额。

### 14.3 已验证与未验证项

已在 WSL（Ubuntu 22.04、内核 5.15）验证：

- namespaces、overlay（rootful 与 userns + `userxattr`）、bind mount、pivot_root。
- 注入文件、WorkDir 自动创建、workspace 可见性。
- 退出码、超时 teardown、session 清理。
- userns 下 uid 映射与文件属主。
- **真实 cgroup v2**（`.wslconfig` 增加 `kernelCommandLine = cgroup_no_v1=all`
  后）：内存硬限额与 OOM kill 通过；超时后 `cgroup.kill` 清空。
- **完整 `go-distributed` e2e**（2 worker / 2 shard / 2 task / 4 episode）：
  4 个 episode 全部成功，每个 task 的 2 个 sample 落在同一 shard，
  `run.json` 全部可读回，`training_eligible=4`，无基础设施失败；
  结束后无 session 目录、mount 或子 cgroup 残留，Docker daemon 未运行。
  host-toolchain 模式还修复了 venv 解释器为符号链接时的挂载问题
  （uv 的 `cpython-3.12-<triple>` 中间链接需要挂载其父目录）。
- **Pi recipe 的真实训练对照**：Pi 1.5.2 在 Go 沙箱中完成 12 个 episode、
  一次 PyTRIO LoRA 更新与 adapter 重评（见 `docs/pi.md`）。
- **eval 沙箱网络隔离**（`go/wsl-sandbox-check.sh`，5/5 通过）：
  `network: "none"` 下连接宿主监听端口失败、`host` 下成功；`/workspace`
  为只读挂载；HumanEval grader 在沙箱内正确解通过、错误解失败。
- **bridge 网络**（WSL2 Ubuntu 22.04、内核 5.15、iptables-nft）：
  Gateway DNAT 可达；宿主 loopback 不可达；外部 DNS 解析与 NAT 出网通过；
  8 个并发 session 获得唯一地址；两个 session 之间连接失败；GC 删除空闲
  bridge 与全局规则，session 结束后无 veth 和 session 防火墙规则残留。

尚未验证：

- 大镜像拉取与磁盘压力。
- 多机部署与共享存储。
- Claude Code / Codex 的真实沙箱任务闭环（工具写结果并评分）；CLI 协议本身
  已通过本地假 Gateway 冒烟。

## 15. 故障排查

| 现象 | 原因 | 处理 |
|---|---|---|
| `requires root on Linux` | 非 root 或非 Linux | 用 root 运行；Windows 仅编译 |
| `cgroup v2 is not available` | `/sys/fs/cgroup/cgroup.controllers` 不存在 | 启用 cgroup v2；或测试时用 `TRAILRIG_RUNTIME_TEST_NO_CGROUP=1`（不验证限额） |
| `mount overlay: ... invalid argument` | 内核不支持 userns overlay，或 state dir 含 `,:` | 检查内核版本；换 state dir；userns 下确认 `userxattr` 回退日志 |
| `init.json: permission denied` | userns 下宿主 root 未映射，state 目录在 0700 路径下 | 把 state/workspace 放到可穿越目录；确认运行器对 runUID 可读 |
| `chdir /workspace: no such file or directory` | WorkDir 不存在且未创建 | 运行时已自动创建；若自定义挂载遮住该路径，确保持久目录存在 |
| `bridge NAT requires iptables-nft or iptables` | 宿主缺少防火墙工具 | 安装 iptables-nft/iptables，或显式使用 `network: "host"` |
| `enable route_localnet on trailrig0` | bridge 已创建但 sysctl 不可写 | 以 root 运行并检查 `/proc/sys/net/ipv4/conf/trailrig0` |
| bridge 地址池耗尽或 veth 残留 | worker 崩溃后 lease 未释放 | 运行 `trailrig-sandbox gc`，再检查 `/sys/class/net/trh*` |
| 超时后进程不退出 | cgroup.kill 不可用且 init 未被杀 | 运行时已有 init PID 兜底；检查 `Pdeathsig` 是否被顶层进程屏蔽 |
| 输出被截断 | 每流默认 1 MiB | 调整 `--output-limit` 或 worker `--output-limit` |
| 镜像重复拉取 | digest 或 mirror 缓存被清 | 检查 `<state>/images`、`<state>/mirrors` |

## 16. 已知限制与路线图

### 当前限制（M1 完成，P0 完成，M2 进行中）

- 默认 `host` 网络：harness 可直接访问宿主和外部网络；`none` 完全禁网；
  `bridge` 可访问 Gateway 与外部网络，但当前没有 gateway-only 白名单。
- 无 seccomp/AppArmor；无 syscall 过滤。
- rootful 模式默认关闭 userns 时，harness 是宿主 root（capability 已清空）。
- 无 rootless；无 user namespace 内的其他 UID 映射。
- 镜像扁平存储，无 layer 复用、无 GC。
- `Mounts`/`Files` 完全信任 LaunchPlan。

### M2 进度

- ✅ `CLONE_NEWNET` 空网络命名空间（`network: "none"`），用于 eval 沙箱。
- ✅ eval 沙箱：`sandbox_humaneval` 用同一运行时评分（workspace 只读、
  无网络、内存限额）。
- ✅ `pi` / `claude_code` / `codex` harness recipe（host-toolchain + 只读 CLI
  挂载 + 按 session 生成配置）；`opencode`、`dsh` 尚未移植。
- ✅ `Mount` 同时接受 `readonly` 与 `read_only`。
- ✅ 多步训练与 sidecar sampler 热切换（`--steps` / `--save-every`，
  `POST /v1/admin/sampler`）。
- ✅ veth/bridge/NAT、session 隔离、IPAM、DNS 与 `trailrig-sandbox gc`。
- ⬜ gateway-only 出网白名单。
- ⬜ `opencode` / `dsh` recipe；Claude Code、Codex 真实沙箱任务闭环。
- ⬜ 分片心跳接管。
- ⬜ 镜像层复用与 GC。

### M3

- seccomp 策略、AppArmor 等价加固。
- rootless / 多 UID 映射。
- 大规模并发、镜像预热、共享存储。
- 对外安全边界审计与压力测试。

## 17. 源码索引

| 文件 | 关注点 |
|---|---|
| `go/internal/runtime/spec.go` | 数据契约、默认值、校验 |
| `go/internal/runtime/runtime_linux.go` | `New`、`Run`、session 目录、cgroup 接入、执行与超时 |
| `go/internal/runtime/init_linux.go` | init 协议、overlay/挂载/pivot_root、信号、capability 清理 |
| `go/internal/runtime/cgroup_linux.go` | cgroup v2 限额、kill、OOM 探测 |
| `go/internal/runtime/network_linux.go` | bridge/veth、IPAM、NAT、Gateway DNAT、DNS 与 GC |
| `go/internal/runtime/util.go` | 容器路径、PATH、输出截断 |
| `go/internal/image/store.go` | 拉取、digest 缓存、原子发布、import |
| `go/internal/image/extract.go` | tar 安全解包、whiteout、权限处理 |
| `go/cmd/trailrig-sandbox/main.go` | CLI：run/pull/import/gc |
| `go/cmd/trailrig-worker/main.go` | worker flag 与运行时初始化 |
| `go/internal/worker/executor.go` | LaunchPlan → Spec、结果读取、日志落盘 |
| `go/internal/runtime/runtime_linux_test.go` | Linux 集成测试与 no-cgroup 测试路径 |
