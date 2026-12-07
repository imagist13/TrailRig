//go:build linux

package runtime

import (
	"bytes"
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"
)

func TestMain(m *testing.M) {
	MaybeRunInit()
	os.Exit(m.Run())
}

func requireRuntime(t *testing.T) {
	t.Helper()
	if os.Geteuid() != 0 {
		t.Skip("sandbox integration tests require root")
	}
	if os.Getenv("TRAILRIG_RUNTIME_TEST") != "1" {
		t.Skip("set TRAILRIG_RUNTIME_TEST=1 to run sandbox integration tests")
	}
	if _, err := os.Stat("/sys/fs/cgroup/cgroup.controllers"); err != nil &&
		os.Getenv("TRAILRIG_RUNTIME_TEST_NO_CGROUP") != "1" {
		t.Skip("cgroup v2 is required; set TRAILRIG_RUNTIME_TEST_NO_CGROUP=1 to skip limits")
	}
	if _, err := os.Stat("/bin/sh"); err != nil {
		t.Skip("/bin/sh is required for the harness fixture")
	}
}

func requireNetworkRuntime(t *testing.T) {
	t.Helper()
	requireRuntime(t)
	if os.Getenv("TRAILRIG_NET_TEST") != "1" {
		t.Skip("set TRAILRIG_NET_TEST=1 to run bridge network integration tests")
	}
	if _, err := os.Stat("/usr/bin/python3"); err != nil {
		t.Skip("/usr/bin/python3 is required for network probes")
	}
	if _, err := findNetworkTool("ip"); err != nil {
		t.Skip("iproute2 is required for bridge network tests")
	}
	if _, err := findNetworkTool("bridge"); err != nil {
		t.Skip("the bridge command is required for bridge network tests")
	}
	if _, err := findNetworkTool("iptables-nft"); err != nil {
		if _, err = findNetworkTool("iptables"); err != nil {
			t.Skip("iptables is required for bridge network tests")
		}
	}
}

type noopLimiter struct{}

func (noopLimiter) Add(int) error { return nil }
func (noopLimiter) Kill()         {}
func (noopLimiter) Remove() error { return nil }
func (noopLimiter) OOMKilled() bool {
	return false
}

// useNoopLimiter exercises namespaces, mounts, and teardown on hosts without a
// delegated cgroup v2 hierarchy. Limit enforcement itself is then untested.
func useNoopLimiter(t *testing.T, sandbox *Runtime) {
	t.Helper()
	if os.Getenv("TRAILRIG_RUNTIME_TEST_NO_CGROUP") == "1" {
		sandbox.newLimiter = func(string, string, Limits) (cgroupLimiter, error) {
			return noopLimiter{}, nil
		}
	}
}

func bindMounts() []Mount {
	var mounts []Mount
	for _, host := range []string{"/bin", "/sbin", "/usr", "/lib", "/lib64", "/lib32"} {
		if _, err := os.Stat(host); err != nil {
			continue
		}
		mounts = append(mounts, Mount{Source: host, Target: host, ReadOnly: true})
	}
	return mounts
}

func newTestRuntime(t *testing.T) *Runtime {
	t.Helper()
	sandbox, err := New(Options{
		StateDir: filepath.Join(t.TempDir(), "state"),
		Logger:   nil,
	})
	if err != nil {
		t.Fatalf("runtime.New: %v", err)
	}
	useNoopLimiter(t, sandbox)
	return sandbox
}

func TestRunSandbox(t *testing.T) {
	requireRuntime(t)
	base := t.TempDir()
	rootfs := filepath.Join(base, "rootfs")
	if err := os.Mkdir(rootfs, 0o755); err != nil {
		t.Fatal(err)
	}
	workspace := filepath.Join(base, "workspace")

	result, err := newTestRuntime(t).Run(context.Background(), Spec{
		Name:           "smoke",
		RootFS:         rootfs,
		Command:        []string{"/bin/sh", "-c", "echo hello; echo ran > /workspace/out.txt; cat /opt/msg"},
		Workspace:      workspace,
		Mounts:         bindMounts(),
		Files:          map[string]string{"/opt/msg": "injected\n"},
		TimeoutSeconds: 30,
	})
	if err != nil {
		t.Fatalf("Run: %v\nstderr: %s", err, result.Stderr)
	}
	if result.ExitCode != 0 || result.TimedOut {
		t.Fatalf("result = %+v\nstderr: %s", result, result.Stderr)
	}
	if !strings.Contains(result.Stdout, "hello") || !strings.Contains(result.Stdout, "injected") {
		t.Fatalf("stdout = %q", result.Stdout)
	}
	data, err := os.ReadFile(filepath.Join(workspace, "out.txt"))
	if err != nil || string(data) != "ran\n" {
		t.Fatalf("workspace output = %q, %v", data, err)
	}
}

func TestRunSandboxExitCodeAndTimeout(t *testing.T) {
	requireRuntime(t)
	sandbox := newTestRuntime(t)
	rootfs := t.TempDir()

	result, err := sandbox.Run(context.Background(), Spec{
		Name:           "exit",
		RootFS:         rootfs,
		Command:        []string{"/bin/sh", "-c", "exit 7"},
		Mounts:         bindMounts(),
		TimeoutSeconds: 30,
	})
	if err != nil {
		t.Fatalf("exit run: %v\nstderr: %s", err, result.Stderr)
	}
	if result.ExitCode != 7 {
		t.Fatalf("exit code = %d, want 7", result.ExitCode)
	}

	start := time.Now()
	result, err = sandbox.Run(context.Background(), Spec{
		Name:           "timeout",
		RootFS:         rootfs,
		Command:        []string{"/bin/sh", "-c", "sleep 30"},
		Mounts:         bindMounts(),
		TimeoutSeconds: 1,
	})
	if err != nil {
		t.Fatalf("timeout run: %v\nstderr: %s", err, result.Stderr)
	}
	if !result.TimedOut {
		t.Fatalf("result = %+v, want timeout", result)
	}
	if elapsed := time.Since(start); elapsed > 15*time.Second {
		t.Fatalf("timeout took %s", elapsed)
	}
}

func TestRunSandboxEnforcesMemoryLimit(t *testing.T) {
	requireRuntime(t)
	if os.Getenv("TRAILRIG_RUNTIME_TEST_NO_CGROUP") == "1" {
		t.Skip("memory limits require a real cgroup v2 hierarchy")
	}
	if _, err := os.Stat("/usr/bin/python3"); err != nil {
		t.Skip("/usr/bin/python3 is required to allocate memory")
	}
	rootfs := t.TempDir()
	result, err := newTestRuntime(t).Run(context.Background(), Spec{
		Name:    "oom",
		RootFS:  rootfs,
		Command: []string{"/usr/bin/python3", "-c", "x = bytearray(512 * 1024 * 1024); print(len(x))"},
		Mounts:  bindMounts(),
		Limits: Limits{
			MemoryBytes: 64 << 20,
			Pids:        32,
			CPUQuota:    50000,
			CPUPeriod:   100000,
		},
		TimeoutSeconds: 30,
	})
	if err != nil {
		t.Fatalf("Run: %v\nstderr: %s", err, result.Stderr)
	}
	if !result.OOMKilled && result.ExitCode != 137 {
		t.Fatalf("result = %+v, want an OOM kill", result)
	}
}

func TestRunSandboxUserNamespace(t *testing.T) {
	requireRuntime(t)
	// t.TempDir parents are 0700 and owned by host root, which the unmapped
	// container uid cannot traverse; use a shallow directory under /tmp.
	base, err := os.MkdirTemp("", "trailrig-userns-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(base) })
	if err = os.Chmod(base, 0o755); err != nil {
		t.Fatal(err)
	}
	rootfs := filepath.Join(base, "rootfs")
	if err = os.Mkdir(rootfs, 0o755); err != nil {
		t.Fatal(err)
	}
	workspace := filepath.Join(base, "workspace")
	sandbox, err := New(Options{
		StateDir:      filepath.Join(base, "state"),
		UserNamespace: true,
		RunUID:        65534,
		RunGID:        65534,
	})
	if err != nil {
		t.Fatalf("runtime.New: %v", err)
	}
	useNoopLimiter(t, sandbox)

	result, err := sandbox.Run(context.Background(), Spec{
		Name:           "userns",
		RootFS:         rootfs,
		Command:        []string{"/bin/sh", "-c", "id -u; echo userns > /workspace/out.txt"},
		Workspace:      workspace,
		Mounts:         bindMounts(),
		TimeoutSeconds: 30,
	})
	if err != nil {
		t.Fatalf("Run: %v\nstderr: %s", err, result.Stderr)
	}
	if result.ExitCode != 0 {
		t.Fatalf("result = %+v\nstderr: %s", result, result.Stderr)
	}
	if strings.TrimSpace(result.Stdout) != "0" {
		t.Fatalf("container uid output = %q", result.Stdout)
	}
	info, err := os.Stat(filepath.Join(workspace, "out.txt"))
	if err != nil {
		t.Fatal(err)
	}
	stat, ok := info.Sys().(*syscall.Stat_t)
	if !ok || int(stat.Uid) != 65534 {
		t.Fatalf("workspace file owner = %v, want 65534", info.Sys())
	}
}

func TestBridgeNetworkReachesGatewayAndBlocksHostLoopback(t *testing.T) {
	requireNetworkRuntime(t)
	requests := make(chan struct{}, 1)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case requests <- struct{}{}:
		default:
		}
		w.WriteHeader(http.StatusNoContent)
	}))
	defer server.Close()
	parsed, err := url.Parse(server.URL)
	if err != nil {
		t.Fatal(err)
	}
	port := parsed.Port()
	base := t.TempDir()
	state := filepath.Join(base, "state")
	rootfs := filepath.Join(base, "rootfs")
	workspace := filepath.Join(base, "workspace")
	if err = os.Mkdir(rootfs, 0o755); err != nil {
		t.Fatal(err)
	}
	sandbox, err := New(Options{StateDir: state})
	if err != nil {
		t.Fatal(err)
	}
	useNoopLimiter(t, sandbox)
	script := fmt.Sprintf(
		"import socket, urllib.request\n"+
			"urllib.request.urlopen('http://10.213.0.1:%s/health', timeout=5).read()\n"+
			"resolver = open('/etc/resolv.conf').read()\n"+
			"assert 'nameserver' in resolver\n"+
			"try:\n"+
			"    socket.create_connection(('127.0.0.1', %s), timeout=1)\n"+
			"except OSError:\n"+
			"    pass\n"+
			"else:\n"+
			"    raise SystemExit(9)\n",
		port,
		port,
	)
	result, err := sandbox.Run(context.Background(), Spec{
		Name:    "bridge-gateway",
		RootFS:  rootfs,
		Command: []string{"/usr/bin/python3", "-c", script},
		Env: map[string]string{
			"OPENAI_BASE_URL": "http://10.213.0.1:" + port + "/v1",
		},
		Workspace: workspace,
		Mounts: append(bindMounts(), Mount{
			Source: "/etc", Target: "/etc", ReadOnly: true,
		}),
		Network:        "bridge",
		TimeoutSeconds: 30,
	})
	if err != nil {
		t.Fatalf("Run: %v\nstderr: %s", err, result.Stderr)
	}
	if result.ExitCode != 0 {
		t.Fatalf("bridge probe exited %d\nstdout: %s\nstderr: %s",
			result.ExitCode, result.Stdout, result.Stderr)
	}
	select {
	case <-requests:
	case <-time.After(time.Second):
		t.Fatal("Gateway request did not cross the bridge DNAT")
	}
	assertNoBridgeSessions(t, state)
}

func TestBridgeNetworkAllocatesUniqueAddresses(t *testing.T) {
	requireNetworkRuntime(t)
	base := t.TempDir()
	state := filepath.Join(base, "state")
	sandbox, err := New(Options{StateDir: state})
	if err != nil {
		t.Fatal(err)
	}
	useNoopLimiter(t, sandbox)

	const sessions = 8
	addresses := make(chan string, sessions)
	errors := make(chan error, sessions)
	var wait sync.WaitGroup
	for index := 0; index < sessions; index++ {
		wait.Add(1)
		go func(index int) {
			defer wait.Done()
			rootfs := filepath.Join(base, fmt.Sprintf("rootfs-%d", index))
			if mkdirErr := os.Mkdir(rootfs, 0o755); mkdirErr != nil {
				errors <- mkdirErr
				return
			}
			result, runErr := sandbox.Run(context.Background(), Spec{
				Name:           fmt.Sprintf("bridge-%d", index),
				RootFS:         rootfs,
				Command:        []string{"/bin/sh", "-c", "sleep 2; /sbin/ip -4 -o addr show dev eth0"},
				Mounts:         bindMounts(),
				Network:        "bridge",
				TimeoutSeconds: 30,
			})
			if runErr != nil {
				errors <- fmt.Errorf("session %d: %w: %s", index, runErr, result.Stderr)
				return
			}
			match := regexp.MustCompile(`inet (10\.213\.[0-9.]+)/`).FindStringSubmatch(result.Stdout)
			if result.ExitCode != 0 || len(match) != 2 {
				errors <- fmt.Errorf("session %d exited %d: %q %s",
					index, result.ExitCode, result.Stdout, result.Stderr)
				return
			}
			addresses <- match[1]
		}(index)
	}
	wait.Wait()
	close(errors)
	close(addresses)
	for err := range errors {
		t.Error(err)
	}
	seen := make(map[string]struct{})
	for address := range addresses {
		if _, exists := seen[address]; exists {
			t.Errorf("duplicate bridge address %s", address)
		}
		seen[address] = struct{}{}
	}
	if len(seen) != sessions {
		t.Errorf("allocated %d unique addresses, want %d", len(seen), sessions)
	}
	assertNoBridgeSessions(t, state)
}

func TestBridgeNetworkCrossProcessInitialization(t *testing.T) {
	requireNetworkRuntime(t)
	base := t.TempDir()
	state := filepath.Join(base, "state")
	const processes = 4
	for index := 0; index < processes; index++ {
		rootfs := filepath.Join(base, fmt.Sprintf("rootfs-%d", index))
		if err := os.Mkdir(rootfs, 0o755); err != nil {
			t.Fatal(err)
		}
	}

	type helperProcess struct {
		command *exec.Cmd
		output  *bytes.Buffer
	}
	children := make([]helperProcess, 0, processes)
	for index := 0; index < processes; index++ {
		command := exec.Command(
			os.Args[0],
			"-test.run=^TestBridgeNetworkCrossProcessHelper$",
			"-test.v",
		)
		command.Env = append(os.Environ(),
			"TRAILRIG_BRIDGE_HELPER=1",
			"TRAILRIG_BRIDGE_STATE="+state,
			"TRAILRIG_BRIDGE_ROOTFS="+filepath.Join(base, fmt.Sprintf("rootfs-%d", index)),
		)
		output := new(bytes.Buffer)
		command.Stdout = output
		command.Stderr = output
		if err := command.Start(); err != nil {
			t.Fatal(err)
		}
		children = append(children, helperProcess{command: command, output: output})
	}
	for index, child := range children {
		if err := child.command.Wait(); err != nil {
			t.Fatalf("helper %d failed: %v\n%s", index, err, child.output)
		}
	}
	assertNoBridgeSessions(t, state)
}

func TestBridgeNetworkCrossProcessHelper(t *testing.T) {
	if os.Getenv("TRAILRIG_BRIDGE_HELPER") != "1" {
		t.Skip("helper process")
	}
	requireRuntime(t)
	sandbox, err := New(Options{StateDir: os.Getenv("TRAILRIG_BRIDGE_STATE")})
	if err != nil {
		t.Fatal(err)
	}
	useNoopLimiter(t, sandbox)
	result, err := sandbox.Run(context.Background(), Spec{
		Name:           "bridge-cross-process",
		RootFS:         os.Getenv("TRAILRIG_BRIDGE_ROOTFS"),
		Command:        []string{"/bin/sh", "-c", "sleep 1"},
		Mounts:         bindMounts(),
		Network:        "bridge",
		TimeoutSeconds: 30,
	})
	if err != nil {
		t.Fatalf("Run: %v\nstderr: %s", err, result.Stderr)
	}
	if result.ExitCode != 0 {
		t.Fatalf("exit=%d stderr=%s", result.ExitCode, result.Stderr)
	}
}

func TestBridgeNetworkOutboundAndDNS(t *testing.T) {
	requireNetworkRuntime(t)
	if os.Getenv("TRAILRIG_NET_OUTBOUND_TEST") != "1" {
		t.Skip("set TRAILRIG_NET_OUTBOUND_TEST=1 to require a reachable external service")
	}
	base := t.TempDir()
	state := filepath.Join(base, "state")
	rootfs := filepath.Join(base, "rootfs")
	if err := os.Mkdir(rootfs, 0o755); err != nil {
		t.Fatal(err)
	}
	sandbox, err := New(Options{StateDir: state})
	if err != nil {
		t.Fatal(err)
	}
	useNoopLimiter(t, sandbox)
	script := "import socket\n" +
		"info = socket.getaddrinfo('pypi.org', 443, socket.AF_INET, socket.SOCK_STREAM)\n" +
		"connection = socket.create_connection(info[0][4], timeout=10)\n" +
		"connection.close()\n"
	result, err := sandbox.Run(context.Background(), Spec{
		Name:           "bridge-outbound",
		RootFS:         rootfs,
		Command:        []string{"/usr/bin/python3", "-c", script},
		Mounts:         bindMounts(),
		Network:        "bridge",
		TimeoutSeconds: 30,
	})
	if err != nil {
		t.Fatalf("Run: %v\nstderr: %s", err, result.Stderr)
	}
	if result.ExitCode != 0 {
		t.Fatalf("DNS/NAT probe exited %d\nstdout: %s\nstderr: %s",
			result.ExitCode, result.Stdout, result.Stderr)
	}
	assertNoBridgeSessions(t, state)
}

func TestBridgeNetworkGC(t *testing.T) {
	requireNetworkRuntime(t)
	base := t.TempDir()
	state := filepath.Join(base, "state")
	rootfs := filepath.Join(base, "rootfs")
	if err := os.Mkdir(rootfs, 0o755); err != nil {
		t.Fatal(err)
	}
	sandbox, err := New(Options{StateDir: state})
	if err != nil {
		t.Fatal(err)
	}
	useNoopLimiter(t, sandbox)
	result, err := sandbox.Run(context.Background(), Spec{
		Name:           "bridge-gc",
		RootFS:         rootfs,
		Command:        []string{"/bin/sh", "-c", "true"},
		Mounts:         bindMounts(),
		Network:        "bridge",
		TimeoutSeconds: 30,
	})
	if err != nil {
		t.Fatalf("Run: %v\nstderr: %s", err, result.Stderr)
	}
	if !hostInterfaceExists(defaultBridgeName) {
		t.Fatal("managed bridge was not created")
	}
	if err = sandbox.GCNetwork(); err != nil {
		t.Fatalf("GCNetwork: %v", err)
	}
	if hostInterfaceExists(defaultBridgeName) {
		t.Fatal("GC did not remove the idle managed bridge")
	}
	for _, rule := range sandbox.network.globalRules() {
		if sandbox.network.ruleExists(rule) {
			t.Fatalf("GC left managed firewall rule: %v", rule.args)
		}
	}
	assertNoBridgeSessions(t, state)
}

func TestBridgeNetworkUserNamespace(t *testing.T) {
	requireNetworkRuntime(t)
	base, err := os.MkdirTemp("", "trailrig-bridge-userns-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(base) })
	if err = os.Chmod(base, 0o755); err != nil {
		t.Fatal(err)
	}
	rootfs := filepath.Join(base, "rootfs")
	workspace := filepath.Join(base, "workspace")
	if err = os.Mkdir(rootfs, 0o755); err != nil {
		t.Fatal(err)
	}
	sandbox, err := New(Options{
		StateDir:      filepath.Join(base, "state"),
		UserNamespace: true,
		RunUID:        65534,
		RunGID:        65534,
	})
	if err != nil {
		t.Fatal(err)
	}
	useNoopLimiter(t, sandbox)
	result, err := sandbox.Run(context.Background(), Spec{
		Name:           "bridge-userns",
		RootFS:         rootfs,
		Command:        []string{"/bin/sh", "-c", "cat /proc/net/dev > /workspace/devices"},
		Workspace:      workspace,
		Mounts:         bindMounts(),
		Network:        "bridge",
		TimeoutSeconds: 30,
	})
	if err != nil {
		t.Fatalf("Run: %v\nstderr: %s", err, result.Stderr)
	}
	data, err := os.ReadFile(filepath.Join(workspace, "devices"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(data), "eth0:") {
		t.Fatalf("bridge interface missing from user namespace: %s", data)
	}
	assertNoBridgeSessions(t, filepath.Join(base, "state"))
}

func TestBridgeNetworkIsolatesSessions(t *testing.T) {
	requireNetworkRuntime(t)
	base := t.TempDir()
	state := filepath.Join(base, "state")
	sandbox, err := New(Options{StateDir: state})
	if err != nil {
		t.Fatal(err)
	}
	useNoopLimiter(t, sandbox)
	rootfs := filepath.Join(base, "rootfs")
	if err = os.Mkdir(rootfs, 0o755); err != nil {
		t.Fatal(err)
	}
	serverWorkspace := filepath.Join(base, "server")
	clientWorkspace := filepath.Join(base, "client")
	serverScript := "import socket, subprocess, time\n" +
		"raw = subprocess.check_output(['/sbin/ip','-4','-o','addr','show','dev','eth0'], text=True)\n" +
		"address = raw.split()[3].split('/')[0]\n" +
		"server = socket.socket()\n" +
		"server.bind(('0.0.0.0', 34567))\n" +
		"server.listen()\n" +
		"open('/workspace/ready','w').write(address)\n" +
		"time.sleep(15)\n"
	serverDone := make(chan error, 1)
	go func() {
		result, runErr := sandbox.Run(context.Background(), Spec{
			Name:           "bridge-server",
			RootFS:         rootfs,
			Command:        []string{"/usr/bin/python3", "-c", serverScript},
			Workspace:      serverWorkspace,
			Mounts:         bindMounts(),
			Network:        "bridge",
			TimeoutSeconds: 30,
		})
		if runErr != nil {
			serverDone <- fmt.Errorf("%w: %s", runErr, result.Stderr)
			return
		}
		serverDone <- nil
	}()

	ready := filepath.Join(serverWorkspace, "ready")
	var serverAddress string
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		data, readErr := os.ReadFile(ready)
		if readErr == nil && strings.TrimSpace(string(data)) != "" {
			serverAddress = strings.TrimSpace(string(data))
			break
		}
		time.Sleep(50 * time.Millisecond)
	}
	if serverAddress == "" {
		select {
		case serverErr := <-serverDone:
			t.Fatalf("server session failed before ready: %v", serverErr)
		default:
		}
		t.Fatal("server session did not become ready")
	}

	clientScript := fmt.Sprintf(
		"import socket\n"+
			"try:\n"+
			"    socket.create_connection((%q, 34567), timeout=2)\n"+
			"except OSError:\n"+
			"    raise SystemExit(0)\n"+
			"raise SystemExit(9)\n",
		serverAddress,
	)
	result, err := sandbox.Run(context.Background(), Spec{
		Name:           "bridge-client",
		RootFS:         rootfs,
		Command:        []string{"/usr/bin/python3", "-c", clientScript},
		Workspace:      clientWorkspace,
		Mounts:         bindMounts(),
		Network:        "bridge",
		TimeoutSeconds: 30,
	})
	if err != nil {
		t.Fatalf("client Run: %v\nstderr: %s", err, result.Stderr)
	}
	if result.ExitCode != 0 {
		t.Fatalf("sessions can reach each other through the bridge: exit=%d stderr=%s",
			result.ExitCode, result.Stderr)
	}
	// The server exits on its own after 15 seconds. Waiting here keeps the
	// cleanup assertions deterministic.
	if serverErr := <-serverDone; serverErr != nil {
		t.Fatal(serverErr)
	}
	assertNoBridgeSessions(t, state)
}

func assertNoBridgeSessions(t *testing.T, state string) {
	t.Helper()
	entries, err := os.ReadDir("/sys/class/net")
	if err != nil {
		t.Fatal(err)
	}
	for _, entry := range entries {
		if strings.HasPrefix(entry.Name(), "trh") {
			t.Errorf("bridge veth %s was not cleaned up", entry.Name())
		}
	}
	data, err := os.ReadFile(filepath.Join(state, "network", bridgeLeasesFile))
	if err != nil {
		t.Fatal(err)
	}
	if strings.TrimSpace(string(data)) != "{}" {
		t.Errorf("bridge lease table was not cleaned up: %s", data)
	}
}
