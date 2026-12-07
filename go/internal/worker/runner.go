package worker

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/trailrig/trailrig/go/internal/control"
	"github.com/trailrig/trailrig/go/internal/runtime"
)

// Config describes one static-shard worker.
type Config struct {
	Coordinator       string
	Token             string
	AgentURL          string
	AgentToken        string
	WorkerID          string
	ShardIndex        int
	ShardCount        int
	Capacity          int
	StateDir          string
	OutputDir         string
	PollInterval      time.Duration
	HeartbeatInterval time.Duration
	ShutdownTimeout   time.Duration
	UserNamespace     bool
	RunUID            int
	RunGID            int
	CgroupRoot        string
	OutputLimit       int64
	BridgeName        string
	BridgeCIDR        string
	Logger            *slog.Logger
}

func (c *Config) applyDefaults() {
	if c.Capacity <= 0 {
		c.Capacity = 1
	}
	if c.PollInterval <= 0 {
		c.PollInterval = 500 * time.Millisecond
	}
	if c.HeartbeatInterval <= 0 {
		c.HeartbeatInterval = 20 * time.Second
	}
	if c.ShutdownTimeout <= 0 {
		c.ShutdownTimeout = 30 * time.Second
	}
	if c.Logger == nil {
		c.Logger = slog.Default()
	}
	if c.WorkerID == "" {
		c.WorkerID = defaultWorkerID()
	}
}

func (c Config) validate() error {
	if c.Coordinator == "" {
		return errors.New("--coordinator is required")
	}
	if c.AgentURL == "" {
		return errors.New("--agent-url is required")
	}
	if c.ShardCount <= 0 || c.ShardIndex < 0 || c.ShardIndex >= c.ShardCount {
		return errors.New("--shard-index must be in [0, --shard-count)")
	}
	if c.Capacity <= 0 {
		return errors.New("--capacity must be positive")
	}
	if c.StateDir == "" {
		return errors.New("--state-dir is required")
	}
	if c.OutputDir == "" {
		return errors.New("--output-dir is required")
	}
	return nil
}

// newSandbox is swapped by tests so runner behavior is testable on hosts
// without the Linux runtime.
var newSandbox = func(options runtime.Options) (sandbox, error) {
	return runtime.New(options)
}

type runner struct {
	config       Config
	control      *ControlClient
	executor     *Executor
	registration control.WorkerRegistration
	logger       *slog.Logger
	stop         chan struct{}
	stopOnce     sync.Once
	fatal        chan error
}

// Run registers the worker for its static shard and processes episodes until
// the context is cancelled.
func Run(ctx context.Context, config Config) error {
	config.applyDefaults()
	if err := config.validate(); err != nil {
		return err
	}
	outputDir, err := filepath.Abs(config.OutputDir)
	if err != nil {
		return err
	}
	if err = os.MkdirAll(outputDir, 0o755); err != nil {
		return fmt.Errorf("create output dir: %w", err)
	}
	box, err := newSandbox(runtime.Options{
		StateDir:      config.StateDir,
		UserNamespace: config.UserNamespace,
		RunUID:        config.RunUID,
		RunGID:        config.RunGID,
		CgroupRoot:    config.CgroupRoot,
		OutputLimit:   config.OutputLimit,
		BridgeName:    config.BridgeName,
		BridgeCIDR:    config.BridgeCIDR,
		Logger:        config.Logger,
	})
	if err != nil {
		return err
	}
	agent := NewAgentClient(config.AgentURL, config.AgentToken)
	worker := &runner{
		config:  config,
		control: NewControlClient(config.Coordinator, config.Token),
		executor: NewExecutor(
			config.WorkerID, agent, box, outputDir, config.Logger,
		),
		registration: control.WorkerRegistration{
			WorkerID:   config.WorkerID,
			ShardIndex: config.ShardIndex,
			ShardCount: config.ShardCount,
			Capacity:   config.Capacity,
		},
		logger: config.Logger,
		stop:   make(chan struct{}),
		fatal:  make(chan error, 1),
	}
	return worker.run(ctx)
}

func (r *runner) run(ctx context.Context) error {
	if err := r.registerWithRetry(ctx); err != nil {
		return err
	}
	r.logger.Info("worker registered",
		"worker", r.config.WorkerID,
		"shard", r.config.ShardIndex,
		"shards", r.config.ShardCount,
		"capacity", r.config.Capacity)

	var wait sync.WaitGroup
	for slot := 0; slot < r.config.Capacity; slot++ {
		wait.Add(1)
		go func(slot int) {
			defer wait.Done()
			r.slot(ctx, slot)
		}(slot)
	}
	go r.heartbeatLoop(ctx)

	var runErr error
	select {
	case <-ctx.Done():
		r.logger.Info("worker shutting down")
	case runErr = <-r.fatal:
		r.logger.Error("worker stopping after fatal error", "error", runErr)
	}
	r.close()

	finished := make(chan struct{})
	go func() {
		wait.Wait()
		close(finished)
	}()
	select {
	case <-finished:
	case <-time.After(r.config.ShutdownTimeout):
		r.logger.Warn("shutdown timed out with episodes still running",
			"timeout", r.config.ShutdownTimeout)
	}
	return runErr
}

func (r *runner) close() {
	r.stopOnce.Do(func() { close(r.stop) })
}

func (r *runner) slot(ctx context.Context, slot int) {
	for {
		select {
		case <-r.stop:
			return
		case <-ctx.Done():
			return
		default:
		}

		claimContext, cancel := context.WithTimeout(context.Background(), 15*time.Second)
		episode, err := r.control.Claim(
			claimContext,
			r.config.WorkerID,
			r.config.ShardIndex,
			r.config.Capacity,
		)
		cancel()
		if err != nil {
			if isStatus(err, http.StatusNotFound) {
				if registerErr := r.registerWithRetry(ctx); registerErr != nil {
					r.triggerFatal(registerErr)
					return
				}
			} else {
				r.logger.Warn("claim failed", "slot", slot, "error", err)
			}
			if !r.pause(ctx) {
				return
			}
			continue
		}
		if episode == nil {
			if !r.pause(ctx) {
				return
			}
			continue
		}

		completion, processErr := r.executor.Process(context.Background(), episode)
		completeContext, cancelComplete := context.WithTimeout(context.Background(), 30*time.Second)
		completeErr := r.control.Complete(completeContext, episode.EpisodeID, completion)
		cancelComplete()
		if completeErr != nil {
			r.logger.Error("complete episode failed",
				"episode", episode.EpisodeID, "error", completeErr)
		}
		if processErr != nil {
			r.logger.Warn("episode failed",
				"episode", episode.EpisodeID, "error", processErr)
		} else {
			r.logger.Info("episode completed",
				"episode", episode.EpisodeID,
				"reward", completion.Reward,
				"error", completion.Error)
		}
	}
}

func (r *runner) pause(ctx context.Context) bool {
	timer := time.NewTimer(r.config.PollInterval)
	defer timer.Stop()
	select {
	case <-timer.C:
		return true
	case <-r.stop:
		return false
	case <-ctx.Done():
		return false
	}
}

func (r *runner) heartbeatLoop(ctx context.Context) {
	ticker := time.NewTicker(r.config.HeartbeatInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-r.stop:
			return
		case <-ticker.C:
			heartbeatContext, cancel := context.WithTimeout(context.Background(), 15*time.Second)
			err := r.control.Heartbeat(heartbeatContext, r.registration)
			cancel()
			if err == nil {
				continue
			}
			if isStatus(err, http.StatusNotFound) {
				if registerErr := r.registerWithRetry(ctx); registerErr != nil {
					r.triggerFatal(registerErr)
					return
				}
				continue
			}
			r.logger.Warn("heartbeat failed", "error", err)
		}
	}
}

func (r *runner) registerWithRetry(ctx context.Context) error {
	for {
		registerContext, cancel := context.WithTimeout(context.Background(), 15*time.Second)
		err := r.control.Register(registerContext, r.registration)
		cancel()
		if err == nil {
			return nil
		}
		// 4xx registration errors are configuration problems and will not fix
		// themselves; 409 means another worker owns the shard.
		if !isUnavailable(err) && !isStatus(err, http.StatusConflict) {
			return fmt.Errorf("register worker: %w", err)
		}
		if isStatus(err, http.StatusConflict) {
			return fmt.Errorf("register worker: %w", err)
		}
		r.logger.Warn("registration unavailable; retrying", "error", err)
		timer := time.NewTimer(2 * time.Second)
		select {
		case <-ctx.Done():
			timer.Stop()
			return ctx.Err()
		case <-r.stop:
			timer.Stop()
			return errors.New("worker stopping")
		case <-timer.C:
		}
	}
}

func (r *runner) triggerFatal(err error) {
	select {
	case r.fatal <- err:
	default:
	}
	r.close()
}

func defaultWorkerID() string {
	host, err := os.Hostname()
	if err != nil || host == "" {
		host = "worker"
	}
	buffer := make([]byte, 4)
	if _, err = rand.Read(buffer); err != nil {
		return host
	}
	return safeToken(host) + "-" + hex.EncodeToString(buffer)
}
