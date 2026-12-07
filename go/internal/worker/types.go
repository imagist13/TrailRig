package worker

import (
	"encoding/json"
	"errors"
	"fmt"

	"github.com/trailrig/trailrig/go/internal/runtime"
)

// LaunchPlan is produced by the Python agent sidecar. The worker treats it as
// opaque policy: it contains the image, command, mounts and limits for one
// attempt but never the task semantics or reward.
type LaunchPlan struct {
	Name           string            `json:"name,omitempty"`
	Image          string            `json:"image,omitempty"`
	Command        []string          `json:"command"`
	Env            map[string]string `json:"env,omitempty"`
	WorkDir        string            `json:"workdir,omitempty"`
	Mounts         []runtime.Mount   `json:"mounts,omitempty"`
	Files          map[string]string `json:"files,omitempty"`
	Fixture        string            `json:"fixture,omitempty"`
	ResultFile     string            `json:"result_file,omitempty"`
	TimeoutSeconds int               `json:"timeout_seconds,omitempty"`
	Limits         runtime.Limits    `json:"limits,omitempty"`
	Network        string            `json:"network,omitempty"`
	KeepSession    bool              `json:"keep_session,omitempty"`
}

func (plan LaunchPlan) validate() error {
	if len(plan.Command) == 0 || plan.Command[0] == "" {
		return errors.New("launch plan requires a command")
	}
	if plan.TimeoutSeconds < 0 {
		return errors.New("launch plan timeout must not be negative")
	}
	switch plan.Network {
	case "", "host", "none", "bridge":
	default:
		return fmt.Errorf("launch plan network %q is not supported", plan.Network)
	}
	if plan.ResultFile != "" {
		if _, err := safeRelative(plan.ResultFile); err != nil {
			return fmt.Errorf("result file: %w", err)
		}
	}
	for target := range plan.Files {
		if target == "" || target[0] != '/' {
			return fmt.Errorf("injected file target %q must be an absolute container path", target)
		}
	}
	return nil
}

// BeginRequest opens one harness session and asks for a launch plan.
type BeginRequest struct {
	EpisodeID    string          `json:"episode_id"`
	ExperimentID string          `json:"experiment_id"`
	TaskID       string          `json:"task_id"`
	GroupID      string          `json:"group_id"`
	SampleIndex  int             `json:"sample_index"`
	Task         json.RawMessage `json:"task"`
	Workspace    string          `json:"workspace"`
}

// BeginResponse returns the session identity and the plan to execute.
type BeginResponse struct {
	SessionID string     `json:"session_id"`
	RunID     string     `json:"run_id"`
	Plan      LaunchPlan `json:"plan"`
}

// FinishRequest reports the sandbox outcome to the sidecar, which owns
// exchange capture, reward scoring and the HarnessRun record.
type FinishRequest struct {
	ExitCode *int           `json:"exit_code"`
	TimedOut bool           `json:"timed_out"`
	Error    string         `json:"error,omitempty"`
	Stdout   string         `json:"stdout"`
	Stderr   string         `json:"stderr"`
	Result   map[string]any `json:"result,omitempty"`
}

// FinishResponse is the small result the control plane records.
type FinishResponse struct {
	RunPath  string  `json:"run_path"`
	Reward   float64 `json:"reward"`
	Eligible bool    `json:"eligible"`
	Success  bool    `json:"success"`
	Error    string  `json:"error,omitempty"`
}
