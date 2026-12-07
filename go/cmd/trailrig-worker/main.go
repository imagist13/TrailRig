// Command trailrig-worker executes one static shard of a TrailRig experiment.
// It asks the Python agent sidecar for launch plans, runs each harness inside
// the Go sandbox runtime, and reports results back to the control plane.
package main

import (
	"context"
	"flag"
	"fmt"
	"log/slog"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/trailrig/trailrig/go/internal/runtime"
	"github.com/trailrig/trailrig/go/internal/worker"
)

func main() {
	// A sandbox session re-executes this binary as its init process.
	runtime.MaybeRunInit()
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "trailrig-worker: %v\n", err)
		os.Exit(1)
	}
}

func run() error {
	var (
		coordinator       = flag.String("coordinator", "http://127.0.0.1:8765", "control plane base URL")
		token             = flag.String("token", os.Getenv("TRAILRIG_COORDINATOR_TOKEN"), "control plane bearer token")
		agentURL          = flag.String("agent-url", "http://127.0.0.1:8766", "Python agent sidecar base URL")
		agentToken        = flag.String("agent-token", os.Getenv("TRAILRIG_AGENT_TOKEN"), "agent sidecar bearer token")
		workerID          = flag.String("worker-id", os.Getenv("TRAILRIG_WORKER_ID"), "worker identity (default: hostname + random)")
		shardIndex        = flag.Int("shard-index", 0, "static shard owned by this worker")
		shardCount        = flag.Int("shard-count", 1, "total number of static shards")
		capacity          = flag.Int("capacity", 1, "concurrent episodes")
		stateDir          = flag.String("state-dir", defaultStateDir(), "sandbox state and image cache")
		outputDir         = flag.String("output-dir", "runs", "workspace and log output directory")
		pollInterval      = flag.Duration("poll-interval", 500*time.Millisecond, "delay between empty claims")
		heartbeatInterval = flag.Duration("heartbeat-interval", 20*time.Second, "heartbeat period")
		shutdownTimeout   = flag.Duration("shutdown-timeout", 30*time.Second, "time to wait for in-flight episodes")
		userns            = flag.Bool("userns", false, "map container root to an unprivileged host user")
		runUID            = flag.Int("run-uid", 0, "host uid for container root (user namespace mode)")
		runGID            = flag.Int("run-gid", 0, "host gid for container root (user namespace mode)")
		cgroupRoot        = flag.String("cgroup-root", "/sys/fs/cgroup", "cgroup v2 mount")
		outputLimit       = flag.Int64("output-limit", 4<<20, "bytes captured per stream")
		bridgeName        = flag.String("bridge-name", "trailrig0", "host bridge for bridge network sessions")
		bridgeCIDR        = flag.String("bridge-cidr", "10.213.0.0/16", "IPv4 subnet allocated to bridge sessions")
	)
	flag.Parse()

	logger := slog.New(slog.NewTextHandler(os.Stderr, nil))

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	return worker.Run(ctx, worker.Config{
		Coordinator:       *coordinator,
		Token:             *token,
		AgentURL:          *agentURL,
		AgentToken:        *agentToken,
		WorkerID:          *workerID,
		ShardIndex:        *shardIndex,
		ShardCount:        *shardCount,
		Capacity:          *capacity,
		StateDir:          *stateDir,
		OutputDir:         *outputDir,
		PollInterval:      *pollInterval,
		HeartbeatInterval: *heartbeatInterval,
		ShutdownTimeout:   *shutdownTimeout,
		UserNamespace:     *userns,
		RunUID:            *runUID,
		RunGID:            *runGID,
		CgroupRoot:        *cgroupRoot,
		OutputLimit:       *outputLimit,
		BridgeName:        *bridgeName,
		BridgeCIDR:        *bridgeCIDR,
		Logger:            logger,
	})
}

func defaultStateDir() string {
	home, err := os.UserHomeDir()
	if err != nil {
		return ".trailrig"
	}
	return home + string(os.PathSeparator) + ".trailrig"
}
