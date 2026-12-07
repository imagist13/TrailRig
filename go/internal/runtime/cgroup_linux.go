//go:build linux

package runtime

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"golang.org/x/sys/unix"
)

// cgroupLimiter is the teardown and accounting surface the runtime needs.
type cgroupLimiter interface {
	Add(pid int) error
	Kill()
	Remove() error
	OOMKilled() bool
}

type cgroup struct {
	path string
}

func newCgroup(root, name string, limits Limits) (*cgroup, error) {
	if _, err := os.Stat(filepath.Join(root, "cgroup.controllers")); err != nil {
		return nil, fmt.Errorf("cgroup v2 is not available at %s", root)
	}
	base := filepath.Join(root, "trailrig")
	if err := os.MkdirAll(base, 0o755); err != nil {
		return nil, fmt.Errorf("create cgroup root: %w", err)
	}
	enableControllers(root, base)

	path := filepath.Join(base, safeToken(name))
	if err := os.Mkdir(path, 0o755); err != nil {
		return nil, fmt.Errorf("create cgroup %s: %w", path, err)
	}
	group := &cgroup{path: path}
	writes := []struct {
		file  string
		value string
	}{
		{"memory.max", strconv.FormatInt(limits.MemoryBytes, 10)},
		{"pids.max", strconv.Itoa(limits.Pids)},
		{"cpu.max", fmt.Sprintf("%d %d", limits.CPUQuota, limits.CPUPeriod)},
	}
	for _, write := range writes {
		if err := group.write(write.file, write.value); err != nil {
			_ = os.Remove(path)
			return nil, fmt.Errorf("set %s: %w", write.file, err)
		}
	}
	if limits.MemoryBytes > 0 {
		// Without a swap cap the kernel reclaims by swapping instead of
		// invoking the OOM killer, so memory.max is not a hard limit.
		if _, err := os.Stat(filepath.Join(path, "memory.swap.max")); err == nil {
			if err := group.write("memory.swap.max", "0"); err != nil {
				_ = os.Remove(path)
				return nil, fmt.Errorf("set memory.swap.max: %w", err)
			}
		}
		// Kill the whole sandbox, not just whichever task happened to trip
		// the limit; init and harness must not outlive it.
		_ = group.write("memory.oom.group", "1")
	}
	return group, nil
}

// enableControllers best-effort enables the controllers this runtime needs.
// A busy root cgroup can refuse the write; the per-group writes then surface
// the real error.
func enableControllers(root, base string) {
	data, err := os.ReadFile(filepath.Join(root, "cgroup.controllers"))
	if err != nil {
		return
	}
	available := strings.Fields(string(data))
	enabled := make(map[string]bool, len(available))
	for _, controller := range available {
		enabled[controller] = true
	}
	for _, controller := range []string{"memory", "pids", "cpu"} {
		if !enabled[controller] {
			continue
		}
		file, err := os.OpenFile(filepath.Join(root, "cgroup.subtree_control"), os.O_WRONLY, 0)
		if err != nil {
			continue
		}
		_, _ = file.WriteString("+" + controller)
		_ = file.Close()
		// The parent of the new group must also expose the controller.
		parent, err := os.OpenFile(filepath.Join(base, "cgroup.subtree_control"), os.O_WRONLY, 0)
		if err != nil {
			continue
		}
		_, _ = parent.WriteString("+" + controller)
		_ = parent.Close()
	}
}

func (c *cgroup) Add(pid int) error {
	return c.write("cgroup.procs", strconv.Itoa(pid))
}

func (c *cgroup) Kill() {
	if err := c.write("cgroup.kill", "1"); err == nil {
		c.waitEmpty(2 * time.Second)
		return
	}
	deadline := time.Now().Add(2 * time.Second)
	for {
		pids := c.procs()
		if len(pids) == 0 {
			return
		}
		for _, pid := range pids {
			_ = unix.Kill(pid, unix.SIGKILL)
		}
		if time.Now().After(deadline) {
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
}

func (c *cgroup) Remove() error {
	if len(c.procs()) > 0 {
		c.Kill()
	}
	deadline := time.Now().Add(2 * time.Second)
	for {
		err := os.Remove(c.path)
		if err == nil || errors.Is(err, os.ErrNotExist) {
			return nil
		}
		if !errors.Is(err, unix.EBUSY) || time.Now().After(deadline) {
			return err
		}
		time.Sleep(20 * time.Millisecond)
	}
}

func (c *cgroup) OOMKilled() bool {
	data, err := os.ReadFile(filepath.Join(c.path, "memory.events"))
	if err != nil {
		return false
	}
	for _, line := range strings.Split(string(data), "\n") {
		fields := strings.Fields(line)
		if len(fields) != 2 || fields[0] != "oom_kill" {
			continue
		}
		count, err := strconv.ParseInt(fields[1], 10, 64)
		return err == nil && count > 0
	}
	return false
}

func (c *cgroup) procs() []int {
	data, err := os.ReadFile(filepath.Join(c.path, "cgroup.procs"))
	if err != nil {
		return nil
	}
	var pids []int
	for _, field := range strings.Fields(string(data)) {
		if pid, err := strconv.Atoi(field); err == nil {
			pids = append(pids, pid)
		}
	}
	return pids
}

func (c *cgroup) waitEmpty(timeout time.Duration) {
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if len(c.procs()) == 0 {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func (c *cgroup) write(file, value string) error {
	handle, err := os.OpenFile(filepath.Join(c.path, file), os.O_WRONLY, 0)
	if err != nil {
		return err
	}
	if _, err = handle.WriteString(value); err != nil {
		handle.Close()
		return err
	}
	return handle.Close()
}
