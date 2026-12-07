// Package runtime executes harness commands inside a self-contained Linux
// sandbox: namespaces, a per-session overlayfs, cgroup v2 limits, and a
// re-executed init process. It replaces the container daemon for TrailRig.
package runtime

import (
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
)

// Mount binds a host path into the sandbox.
type Mount struct {
	Source   string `json:"source"`
	Target   string `json:"target"`
	ReadOnly bool   `json:"readonly,omitempty"`
}

// UnmarshalJSON accepts the LaunchPlan spelling "read_only" as well as the
// runtime spelling "readonly". Python plans and eval specs emit "read_only";
// ignoring it would silently bind the host toolchain read-write.
func (m *Mount) UnmarshalJSON(data []byte) error {
	type mount Mount
	aux := struct {
		*mount
		PlanReadOnly bool `json:"read_only"`
	}{mount: (*mount)(m)}
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	if aux.PlanReadOnly {
		m.ReadOnly = true
	}
	return nil
}

// Limits are the cgroup v2 limits applied to a session.
type Limits struct {
	MemoryBytes int64 `json:"memory_bytes,omitempty"`
	Pids        int   `json:"pids,omitempty"`
	CPUQuota    int64 `json:"cpu_quota,omitempty"`
	CPUPeriod   int64 `json:"cpu_period,omitempty"`
}

// Spec describes one sandboxed harness execution.
type Spec struct {
	Name           string            `json:"name,omitempty"`
	Image          string            `json:"image,omitempty"`
	RootFS         string            `json:"rootfs,omitempty"`
	Command        []string          `json:"command"`
	Env            map[string]string `json:"env,omitempty"`
	WorkDir        string            `json:"workdir,omitempty"`
	Workspace      string            `json:"workspace,omitempty"`
	Mounts         []Mount           `json:"mounts,omitempty"`
	Files          map[string]string `json:"files,omitempty"`
	TimeoutSeconds int               `json:"timeout_seconds,omitempty"`
	Limits         Limits            `json:"limits,omitempty"`
	Network        string            `json:"network,omitempty"`
	KeepSession    bool              `json:"keep_session,omitempty"`
}

// Result is the outcome of one execution. A non-zero exit code or a timeout is
// a target failure, not a runtime error.
type Result struct {
	ExitCode   int    `json:"exit_code"`
	TimedOut   bool   `json:"timed_out"`
	OOMKilled  bool   `json:"oom_killed"`
	Stdout     string `json:"stdout"`
	Stderr     string `json:"stderr"`
	DurationMS int64  `json:"duration_ms"`
	SessionDir string `json:"session_dir,omitempty"`
}

func (spec *Spec) applyDefaults() {
	if spec.WorkDir == "" {
		spec.WorkDir = "/workspace"
	}
	if spec.TimeoutSeconds <= 0 {
		spec.TimeoutSeconds = 1800
	}
	if spec.Limits.MemoryBytes == 0 {
		spec.Limits.MemoryBytes = 2 << 30
	}
	if spec.Limits.Pids == 0 {
		spec.Limits.Pids = 256
	}
	if spec.Limits.CPUQuota == 0 {
		spec.Limits.CPUQuota = 200000
	}
	if spec.Limits.CPUPeriod == 0 {
		spec.Limits.CPUPeriod = 100000
	}
	if spec.Network == "" {
		spec.Network = "host"
	}
}

func (spec Spec) validate() error {
	if len(spec.Command) == 0 || spec.Command[0] == "" {
		return errors.New("command is required")
	}
	if spec.Image == "" && spec.RootFS == "" {
		return errors.New("image or rootfs is required")
	}
	if spec.RootFS != "" && !filepath.IsAbs(spec.RootFS) {
		return errors.New("rootfs must be an absolute host path")
	}
	if spec.Workspace != "" && !filepath.IsAbs(spec.Workspace) {
		return errors.New("workspace must be an absolute host path")
	}
	switch spec.Network {
	case "", "host", "none", "bridge":
		// host shares the host network namespace so a sandbox can reach a
		// local gateway; none creates an empty network namespace with no
		// interfaces, used for eval sandboxes; bridge assigns a veth and
		// routes traffic through the host's trailrig bridge.
	default:
		return fmt.Errorf(
			"network %q is not supported; use host, none, or bridge",
			spec.Network,
		)
	}
	// WorkDir is optional; applyDefaults fills it in after validation.
	if spec.WorkDir != "" && !strings.HasPrefix(spec.WorkDir, "/") {
		return errors.New("workdir must be an absolute container path")
	}
	for _, mount := range spec.Mounts {
		if !filepath.IsAbs(mount.Source) {
			return fmt.Errorf("mount source %q must be absolute", mount.Source)
		}
		if !strings.HasPrefix(mount.Target, "/") {
			return fmt.Errorf("mount target %q must be absolute", mount.Target)
		}
	}
	for target := range spec.Files {
		if _, err := containerPath(target); err != nil {
			return err
		}
	}
	return nil
}
