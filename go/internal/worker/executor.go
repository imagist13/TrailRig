package worker

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"path"
	"path/filepath"
	"strings"
	"time"

	"github.com/trailrig/trailrig/go/internal/control"
	"github.com/trailrig/trailrig/go/internal/runtime"
)

const (
	beginTimeout     = 60 * time.Second
	finishTimeout    = 5 * time.Minute
	maxResultBytes   = 2 << 20
	maxStdoutLogSize = 4 << 20
)

// sandbox is the slice of runtime.Runtime the executor depends on, so tests
// can substitute a fake on hosts that cannot run the Linux runtime.
type sandbox interface {
	Run(context.Context, runtime.Spec) (runtime.Result, error)
}

// Executor runs one claimed episode end to end: ask the sidecar for a plan,
// execute it in the Go sandbox, and report the outcome back for scoring.
type Executor struct {
	workerID  string
	agent     *AgentClient
	runtime   sandbox
	outputDir string
	logger    *slog.Logger
}

func NewExecutor(
	workerID string,
	agent *AgentClient,
	box sandbox,
	outputDir string,
	logger *slog.Logger,
) *Executor {
	if logger == nil {
		logger = slog.Default()
	}
	return &Executor{
		workerID:  workerID,
		agent:     agent,
		runtime:   box,
		outputDir: outputDir,
		logger:    logger,
	}
}

func (e *Executor) Process(
	ctx context.Context,
	episode *control.Episode,
) (control.EpisodeCompletion, error) {
	episodeDir := filepath.Join(
		e.outputDir,
		safeToken(episode.ExperimentID),
		safeToken(episode.EpisodeID),
	)
	defer e.cleanupTemporary(episodeDir)
	workspace := filepath.Join(episodeDir, "workspace")
	if err := os.MkdirAll(workspace, 0o755); err != nil {
		return e.fail(episode, fmt.Errorf("create workspace: %w", err))
	}

	beginContext, cancelBegin := context.WithTimeout(ctx, beginTimeout)
	begin, err := e.agent.Begin(beginContext, BeginRequest{
		EpisodeID:    episode.EpisodeID,
		ExperimentID: episode.ExperimentID,
		TaskID:       episode.TaskID,
		GroupID:      episode.GroupID,
		SampleIndex:  episode.SampleIndex,
		Task:         episode.Task,
		Workspace:    workspace,
	})
	cancelBegin()
	if err != nil {
		return e.fail(episode, fmt.Errorf("begin session: %w", err))
	}

	request := FinishRequest{}
	var sandboxResult runtime.Result
	runErr := e.prepareAndRun(ctx, begin, episodeDir, workspace, &sandboxResult)
	if runErr != nil {
		request.Error = runErr.Error()
		e.logger.Warn("sandbox execution failed",
			"episode", episode.EpisodeID, "session", begin.SessionID, "error", runErr)
	}

	request.Stdout = sandboxResult.Stdout
	request.Stderr = sandboxResult.Stderr
	if runErr == nil {
		if sandboxResult.TimedOut {
			request.TimedOut = true
			request.Error = "timeout"
		} else {
			exit := sandboxResult.ExitCode
			request.ExitCode = &exit
			if exit != 0 {
				request.Error = fmt.Sprintf("harness_exit_%d", exit)
			}
		}
		result, resultErr := readResultFile(workspace, begin.Plan.ResultFile)
		if resultErr != nil {
			e.logger.Warn("failed to read harness result",
				"episode", episode.EpisodeID, "error", resultErr)
			request.Result = nil
		} else {
			request.Result = result
		}
		if request.Error == "" && begin.Plan.ResultFile != "" && len(request.Result) == 0 {
			request.Error = "missing_harness_result"
		}
	}
	e.writeLogs(episodeDir, sandboxResult.Stdout, sandboxResult.Stderr)

	finishContext, cancelFinish := context.WithTimeout(context.Background(), finishTimeout)
	response, finishErr := e.agent.Finish(finishContext, begin.SessionID, request)
	cancelFinish()
	if finishErr == nil && response.RunPath != "" {
		return completionFrom(e.workerID, episode, response, request.Error), nil
	}

	if finishErr != nil {
		e.logger.Error("finish session failed",
			"episode", episode.EpisodeID, "session", begin.SessionID, "error", finishErr)
	}
	abortContext, cancelAbort := context.WithTimeout(context.Background(), beginTimeout)
	aborted, abortErr := e.agent.Abort(abortContext, begin.SessionID, request.Error)
	cancelAbort()
	if abortErr == nil && aborted.RunPath != "" {
		return completionFrom(e.workerID, episode, aborted, request.Error), nil
	}
	message := "finish session failed"
	if finishErr != nil {
		message = finishErr.Error()
	}
	if abortErr != nil {
		message = fmt.Sprintf("%s; abort failed: %v", message, abortErr)
	}
	return e.fail(episode, errors.New(message))
}

func (e *Executor) prepareAndRun(
	ctx context.Context,
	begin BeginResponse,
	episodeDir, workspace string,
	result *runtime.Result,
) error {
	plan := begin.Plan
	if plan.Fixture != "" {
		if err := copyFixture(plan.Fixture, workspace); err != nil {
			return fmt.Errorf("copy fixture: %w", err)
		}
	}
	injected, err := writeWorkspaceFiles(workspace, plan.Files)
	if err != nil {
		return err
	}

	spec := runtime.Spec{
		Name:           begin.SessionID,
		Image:          plan.Image,
		Command:        plan.Command,
		Env:            plan.Env,
		WorkDir:        plan.WorkDir,
		Workspace:      workspace,
		Mounts:         plan.Mounts,
		Files:          injected,
		TimeoutSeconds: plan.TimeoutSeconds,
		Limits:         plan.Limits,
		Network:        plan.Network,
		KeepSession:    plan.KeepSession,
	}
	if plan.Image == "" {
		rootfs := filepath.Join(episodeDir, "rootfs")
		if err = os.MkdirAll(rootfs, 0o755); err != nil {
			return fmt.Errorf("create rootfs: %w", err)
		}
		spec.RootFS = rootfs
	}

	timeout := time.Duration(plan.TimeoutSeconds) * time.Second
	if timeout <= 0 {
		timeout = 30 * time.Minute
	}
	runContext, cancel := context.WithTimeout(context.Background(), timeout+2*time.Minute)
	defer cancel()
	ran, runErr := e.runtime.Run(runContext, spec)
	*result = ran
	if runErr != nil {
		return fmt.Errorf("sandbox runtime: %w", runErr)
	}
	return nil
}

func completionFrom(
	workerID string,
	episode *control.Episode,
	response FinishResponse,
	fallbackError string,
) control.EpisodeCompletion {
	message := response.Error
	if message == "" {
		message = fallbackError
	}
	return control.EpisodeCompletion{
		WorkerID:   workerID,
		Status:     "completed",
		Reward:     response.Reward,
		ResultPath: response.RunPath,
		Error:      message,
	}
}

func (e *Executor) fail(
	episode *control.Episode,
	err error,
) (control.EpisodeCompletion, error) {
	return control.EpisodeCompletion{
		WorkerID: e.workerID,
		Status:   "failed",
		Error:    err.Error(),
	}, fmt.Errorf("episode %s: %w", episode.EpisodeID, err)
}

func (e *Executor) writeLogs(episodeDir, stdout, stderr string) {
	if data := truncate(stdout, maxStdoutLogSize); data != "" {
		_ = os.WriteFile(filepath.Join(episodeDir, "stdout.log"), []byte(data), 0o644)
	}
	if data := truncate(stderr, maxStdoutLogSize); data != "" {
		_ = os.WriteFile(filepath.Join(episodeDir, "stderr.log"), []byte(data), 0o644)
	}
}

func (e *Executor) cleanupTemporary(episodeDir string) {
	tempDir := filepath.Join(episodeDir, "tmp")
	if err := os.RemoveAll(tempDir); err != nil && !errors.Is(err, os.ErrNotExist) {
		e.logger.Warn("failed to remove episode temporary directory",
			"directory", tempDir, "error", err)
	}
}

func truncate(value string, limit int) string {
	if len(value) <= limit {
		return value
	}
	return value[:limit]
}

// writeWorkspaceFiles places plan files that target /workspace into the host
// workspace before it is bind-mounted, since injected overlay files under a
// bind mount are hidden. Other targets are returned for overlay injection.
func writeWorkspaceFiles(workspace string, files map[string]string) (map[string]string, error) {
	injected := make(map[string]string)
	for target, content := range files {
		if target != "/workspace" && !strings.HasPrefix(target, "/workspace/") {
			injected[target] = content
			continue
		}
		relative, err := safeRelative(strings.TrimPrefix(target, "/workspace/"))
		if err != nil {
			return nil, fmt.Errorf("workspace file %q: %w", target, err)
		}
		hostPath := filepath.Join(workspace, filepath.FromSlash(relative))
		if err = os.MkdirAll(filepath.Dir(hostPath), 0o755); err != nil {
			return nil, err
		}
		if err = os.WriteFile(hostPath, []byte(content), 0o644); err != nil {
			return nil, err
		}
	}
	return injected, nil
}

func readResultFile(workspace, resultFile string) (map[string]any, error) {
	if resultFile == "" {
		return nil, nil
	}
	relative, err := safeRelative(resultFile)
	if err != nil {
		return nil, err
	}
	handle, err := os.Open(filepath.Join(workspace, filepath.FromSlash(relative)))
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	defer handle.Close()
	data, err := io.ReadAll(io.LimitReader(handle, maxResultBytes))
	if err != nil {
		return nil, err
	}
	if len(data) == 0 {
		return nil, nil
	}
	var payload map[string]any
	if err = json.Unmarshal(data, &payload); err != nil {
		return nil, fmt.Errorf("invalid result JSON: %w", err)
	}
	return payload, nil
}

func copyFixture(source, workspace string) error {
	info, err := os.Stat(source)
	if err != nil {
		return err
	}
	if !info.IsDir() {
		return fmt.Errorf("fixture %s is not a directory", source)
	}
	return filepath.WalkDir(source, func(current string, entry os.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		relative, err := filepath.Rel(source, current)
		if err != nil {
			return err
		}
		if relative == "." {
			return nil
		}
		destination := filepath.Join(workspace, relative)
		info, err := entry.Info()
		if err != nil {
			return err
		}
		switch {
		case entry.IsDir():
			return os.MkdirAll(destination, 0o755)
		case info.Mode()&os.ModeSymlink != 0:
			link, err := os.Readlink(current)
			if err != nil {
				return err
			}
			return os.Symlink(link, destination)
		case info.Mode().IsRegular():
			if err = os.MkdirAll(filepath.Dir(destination), 0o755); err != nil {
				return err
			}
			return copyFile(current, destination, info.Mode().Perm())
		default:
			// Skip devices, sockets and FIFOs; fixtures are source trees.
			return nil
		}
	})
}

func copyFile(source, destination string, mode os.FileMode) error {
	input, err := os.Open(source)
	if err != nil {
		return err
	}
	defer input.Close()
	output, err := os.OpenFile(destination, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, mode)
	if err != nil {
		return err
	}
	if _, err = io.Copy(output, input); err != nil {
		output.Close()
		return err
	}
	return output.Close()
}

func safeRelative(value string) (string, error) {
	if value == "" {
		return "", errors.New("path is empty")
	}
	if strings.ContainsAny(value, "\\\x00") {
		return "", errors.New("path must use forward slashes")
	}
	if strings.HasPrefix(value, "/") || (len(value) >= 2 && value[1] == ':') {
		return "", errors.New("path must be relative")
	}
	cleaned := path.Clean(value)
	if cleaned == "." || cleaned == ".." || strings.HasPrefix(cleaned, "../") {
		return "", errors.New("path escapes its root")
	}
	return cleaned, nil
}

func safeToken(value string) string {
	var builder strings.Builder
	for _, character := range value {
		switch {
		case character >= 'a' && character <= 'z',
			character >= 'A' && character <= 'Z',
			character >= '0' && character <= '9',
			character == '-', character == '_', character == '.':
			builder.WriteRune(character)
		default:
			builder.WriteByte('_')
		}
		if builder.Len() >= 48 {
			break
		}
	}
	if builder.Len() == 0 {
		return "episode"
	}
	return builder.String()
}
