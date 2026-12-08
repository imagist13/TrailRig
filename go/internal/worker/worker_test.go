package worker

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/trailrig/trailrig/go/internal/control"
	"github.com/trailrig/trailrig/go/internal/runtime"
)

type fakeSandbox struct {
	run func(runtime.Spec) (runtime.Result, error)
}

func (f fakeSandbox) Run(_ context.Context, spec runtime.Spec) (runtime.Result, error) {
	return f.run(spec)
}

// writeResultSandbox simulates a harness that writes a result file.
func writeResultSandbox(t *testing.T, exitCode int) fakeSandbox {
	return fakeSandbox{run: func(spec runtime.Spec) (runtime.Result, error) {
		t.Helper()
		if spec.RootFS == "" {
			t.Errorf("expected a rootfs for an image-less plan")
		}
		if _, err := os.Stat(filepath.Join(spec.Workspace, "input.txt")); err != nil {
			t.Errorf("workspace file was not prepared: %v", err)
		}
		tempDir := filepath.Join(filepath.Dir(spec.Workspace), "tmp", "node-compile-cache")
		if err := os.MkdirAll(tempDir, 0o755); err != nil {
			return runtime.Result{}, err
		}
		if err := os.WriteFile(filepath.Join(tempDir, "cache"), []byte("temporary"), 0o644); err != nil {
			return runtime.Result{}, err
		}
		err := os.WriteFile(
			filepath.Join(spec.Workspace, "result.json"),
			[]byte(`{"passed": true}`),
			0o644,
		)
		if err != nil {
			return runtime.Result{}, err
		}
		return runtime.Result{ExitCode: exitCode, Stdout: "harness output"}, nil
	}}
}

// agentServer fakes the Python sidecar for one session.
func agentServer(t *testing.T, reward float64, runPath string) *httptest.Server {
	t.Helper()
	var (
		finalize   FinishRequest
		mux        = http.NewServeMux()
		server     *httptest.Server
		finishOnce sync.Once
	)
	mux.HandleFunc("/v1/sessions", func(w http.ResponseWriter, r *http.Request) {
		var request BeginRequest
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			t.Errorf("decode begin: %v", err)
		}
		if request.EpisodeID != "episode-1" || request.TaskID != "task-1" {
			t.Errorf("unexpected begin request: %+v", request)
		}
		if request.Workspace == "" {
			t.Errorf("begin request is missing a workspace")
		}
		writeJSON(t, w, BeginResponse{
			SessionID: "session-1",
			Plan: LaunchPlan{
				Command:    []string{"true"},
				WorkDir:    "/workspace",
				ResultFile: "result.json",
				Files:      map[string]string{"/workspace/input.txt": "prepared"},
			},
		})
	})
	mux.HandleFunc("/v1/sessions/session-1/finish", func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&finalize); err != nil {
			t.Errorf("decode finish: %v", err)
		}
		finishOnce.Do(func() {
			writeJSON(t, w, FinishResponse{
				RunPath: runPath, Reward: reward, Eligible: true, Success: true,
			})
		})
	})
	server = httptest.NewServer(mux)
	// Cleanups run last-in-first-out: register the assertion before Close so
	// the server has finished handling requests when finalize is read.
	t.Cleanup(func() {
		if finalize.Stdout != "harness output" {
			t.Errorf("finish stdout = %q", finalize.Stdout)
		}
		if finalize.ExitCode == nil {
			t.Errorf("finish request is missing an exit code")
		}
		if passed, _ := finalize.Result["passed"].(bool); !passed {
			t.Errorf("finish result = %v", finalize.Result)
		}
	})
	t.Cleanup(server.Close)
	return server
}

func writeJSON(t *testing.T, w http.ResponseWriter, value any) {
	t.Helper()
	w.Header().Set("Content-Type", "application/json")
	if err := json.NewEncoder(w).Encode(value); err != nil {
		t.Errorf("encode response: %v", err)
	}
}

func episode() *control.Episode {
	return &control.Episode{
		EpisodeID:    "episode-1",
		ExperimentID: "experiment-1",
		TaskID:       "task-1",
		GroupID:      "group-1",
		SampleIndex:  0,
		ShardIndex:   0,
		Status:       "running",
		Task:         json.RawMessage(`{"prompt": "counter"}`),
	}
}

func TestExecutorProcessCompletesEpisode(t *testing.T) {
	server := agentServer(t, 0.75, "/runs/run.json")
	outputDir := t.TempDir()
	executor := NewExecutor(
		"worker-1",
		NewAgentClient(server.URL, ""),
		writeResultSandbox(t, 0),
		outputDir,
		nil,
	)

	completion, err := executor.Process(context.Background(), episode())
	if err != nil {
		t.Fatalf("Process: %v", err)
	}
	if completion.Status != "completed" {
		t.Errorf("status = %q", completion.Status)
	}
	if completion.Reward != 0.75 {
		t.Errorf("reward = %v", completion.Reward)
	}
	if completion.ResultPath != "/runs/run.json" {
		t.Errorf("result path = %q", completion.ResultPath)
	}
	if completion.WorkerID != "worker-1" {
		t.Errorf("worker = %q", completion.WorkerID)
	}
	if completion.Error != "" {
		t.Errorf("unexpected error: %q", completion.Error)
	}

	stdout, err := os.ReadFile(filepath.Join(
		outputDir, "experiment-1", "episode-1", "stdout.log",
	))
	if err != nil {
		t.Fatalf("read stdout log: %v", err)
	}
	if string(stdout) != "harness output" {
		t.Errorf("stdout log = %q", stdout)
	}
	if _, err := os.Stat(filepath.Join(outputDir, "experiment-1", "episode-1", "tmp")); !os.IsNotExist(err) {
		t.Errorf("episode temporary directory was not removed: %v", err)
	}
}

func TestExecutorProcessHarnessFailureIsCompleted(t *testing.T) {
	server := agentServer(t, 0, "/runs/failed.json")
	executor := NewExecutor(
		"worker-1",
		NewAgentClient(server.URL, ""),
		writeResultSandbox(t, 3),
		t.TempDir(),
		nil,
	)

	completion, err := executor.Process(context.Background(), episode())
	if err != nil {
		t.Fatalf("Process: %v", err)
	}
	if completion.Status != "completed" {
		t.Errorf("status = %q", completion.Status)
	}
	if completion.Error != "harness_exit_3" {
		t.Errorf("error = %q", completion.Error)
	}
}

func TestLaunchPlanValidation(t *testing.T) {
	valid := LaunchPlan{Command: []string{"true"}}
	if err := valid.validate(); err != nil {
		t.Errorf("valid plan rejected: %v", err)
	}
	cases := map[string]LaunchPlan{
		"empty command":    {},
		"negative timeout": {Command: []string{"true"}, TimeoutSeconds: -1},
		"absolute result":  {Command: []string{"true"}, ResultFile: "/etc/passwd"},
		"escaping result":  {Command: []string{"true"}, ResultFile: "../escape.json"},
		"relative file":    {Command: []string{"true"}, Files: map[string]string{"tmp/x": "x"}},
		"unknown network":  {Command: []string{"true"}, Network: "overlay"},
	}
	for name, plan := range cases {
		if err := plan.validate(); err == nil {
			t.Errorf("%s: expected validation error", name)
		}
	}
}

func TestSafeRelative(t *testing.T) {
	accepted := map[string]string{
		"result.json":   "result.json",
		"./result.json": "result.json",
		"a/b/../c.json": "a/c.json",
	}
	for input, expected := range accepted {
		actual, err := safeRelative(input)
		if err != nil {
			t.Errorf("safeRelative(%q): %v", input, err)
		} else if actual != expected {
			t.Errorf("safeRelative(%q) = %q, want %q", input, actual, expected)
		}
	}
	for _, input := range []string{"", "/etc/passwd", "C:/x", `a\b`, "..", "../x", "."} {
		if _, err := safeRelative(input); err == nil {
			t.Errorf("safeRelative(%q): expected error", input)
		}
	}
}

func TestControlClientClaimNoContent(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/shards/2/claim" {
			t.Errorf("unexpected path %s", r.URL.Path)
		}
		w.WriteHeader(http.StatusNoContent)
	}))
	defer server.Close()

	episode, err := NewControlClient(server.URL, "token").Claim(
		context.Background(), "worker-1", 2, 1,
	)
	if err != nil {
		t.Fatalf("Claim: %v", err)
	}
	if episode != nil {
		t.Errorf("expected no episode, got %+v", episode)
	}
}

func TestRunProcessesStaticShard(t *testing.T) {
	var (
		claims      atomic.Int32
		completed   = make(chan control.EpisodeCompletion, 1)
		completions []control.EpisodeCompletion
		mu          sync.Mutex
	)
	controlServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == "/v1/workers/register":
			w.WriteHeader(http.StatusOK)
		case r.URL.Path == "/v1/workers/heartbeat":
			w.WriteHeader(http.StatusOK)
		case r.URL.Path == "/v1/shards/0/claim":
			if claims.Add(1) == 1 {
				writeJSON(t, w, episode())
				return
			}
			w.WriteHeader(http.StatusNoContent)
		case r.URL.Path == "/v1/episodes/episode-1/complete":
			var completion control.EpisodeCompletion
			if err := json.NewDecoder(r.Body).Decode(&completion); err != nil {
				t.Errorf("decode completion: %v", err)
			}
			mu.Lock()
			completions = append(completions, completion)
			mu.Unlock()
			select {
			case completed <- completion:
			default:
			}
			w.WriteHeader(http.StatusOK)
		default:
			t.Errorf("unexpected control request %s", r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer controlServer.Close()

	agent := agentServer(t, 0.5, "/runs/run.json")
	previous := newSandbox
	newSandbox = func(runtime.Options) (sandbox, error) {
		return writeResultSandbox(t, 0), nil
	}
	defer func() { newSandbox = previous }()

	ctx, cancel := context.WithCancel(context.Background())
	errorsChannel := make(chan error, 1)
	go func() {
		errorsChannel <- Run(ctx, Config{
			Coordinator:  controlServer.URL,
			AgentURL:     agent.URL,
			WorkerID:     "worker-1",
			ShardIndex:   0,
			ShardCount:   1,
			Capacity:     1,
			StateDir:     t.TempDir(),
			OutputDir:    t.TempDir(),
			PollInterval: 10 * time.Millisecond,
		})
	}()

	select {
	case completion := <-completed:
		if completion.WorkerID != "worker-1" {
			t.Errorf("completion worker = %q", completion.WorkerID)
		}
		if completion.Reward != 0.5 {
			t.Errorf("completion reward = %v", completion.Reward)
		}
		if completion.Status != "completed" {
			t.Errorf("completion status = %q", completion.Status)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("worker did not complete an episode")
	}
	cancel()
	select {
	case err := <-errorsChannel:
		if err != nil && !errors.Is(err, context.Canceled) {
			t.Fatalf("Run: %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("worker did not shut down")
	}
	mu.Lock()
	defer mu.Unlock()
	if len(completions) != 1 {
		t.Errorf("completions = %d, want 1", len(completions))
	}
}

func TestConfigValidation(t *testing.T) {
	config := Config{
		Coordinator: "http://control", AgentURL: "http://agent",
		ShardCount: 2, Capacity: 1, StateDir: "state", OutputDir: "out",
	}
	config.applyDefaults()
	if err := config.validate(); err != nil {
		t.Fatalf("valid config rejected: %v", err)
	}
	bad := []Config{
		{AgentURL: "http://agent", ShardCount: 1, StateDir: "s", OutputDir: "o"},
		{Coordinator: "http://control", ShardCount: 1, StateDir: "s", OutputDir: "o"},
		{Coordinator: "http://control", AgentURL: "http://agent", ShardIndex: 2, ShardCount: 2, StateDir: "s", OutputDir: "o"},
		{Coordinator: "http://control", AgentURL: "http://agent", ShardCount: 1},
	}
	for index, candidate := range bad {
		candidate.applyDefaults()
		if err := candidate.validate(); err == nil {
			t.Errorf("case %d: expected validation error", index)
		}
	}
	if defaultWorkerID() == "" {
		t.Errorf("default worker id is empty")
	}
}
