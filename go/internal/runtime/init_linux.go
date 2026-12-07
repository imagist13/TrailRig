//go:build linux

package runtime

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"syscall"

	"golang.org/x/sys/unix"
)

type initConfig struct {
	SessionID     string               `json:"session_id"`
	RootFS        string               `json:"rootfs"`
	Upper         string               `json:"upper"`
	Work          string               `json:"work"`
	Merged        string               `json:"merged"`
	Mounts        []Mount              `json:"mounts"`
	WorkDir       string               `json:"workdir"`
	Command       []string             `json:"command"`
	Env           map[string]string    `json:"env"`
	UserNamespace bool                 `json:"user_namespace"`
	Network       *bridgeNetworkConfig `json:"network,omitempty"`
}

// MaybeRunInit checks whether this process was re-executed as a sandbox init
// and, if so, runs the init loop and exits. Every binary that calls Runtime.Run
// must invoke this first.
func MaybeRunInit() bool {
	if len(os.Args) < 2 || os.Args[1] != initArg {
		return false
	}
	os.Exit(initMain())
	return true
}

func initMain() int {
	status := os.NewFile(4, "trailrig-status")
	if status == nil {
		fmt.Fprintln(os.Stderr, "trailrig-init: status channel missing")
		return 127
	}
	defer status.Close()

	fail := func(err error) int {
		message := strings.NewReplacer("\n", " ", "\r", " ").Replace(err.Error())
		_, _ = fmt.Fprintf(status, "ERROR %s\n", message)
		_, _ = fmt.Fprintf(os.Stderr, "trailrig-init: %v\n", err)
		return 127
	}

	control := os.NewFile(3, "trailrig-control")
	if control == nil {
		return fail(errors.New("control channel missing"))
	}
	gate := make([]byte, 1)
	if count, err := control.Read(gate); count != 1 {
		_ = control.Close()
		if err == nil {
			err = errors.New("control channel closed")
		}
		return fail(err)
	}
	_ = control.Close()

	configPath := os.Getenv("TRAILRIG_INIT_CONFIG")
	if configPath == "" {
		return fail(errors.New("TRAILRIG_INIT_CONFIG is not set"))
	}
	data, err := os.ReadFile(configPath)
	if err != nil {
		return fail(err)
	}
	var config initConfig
	if err = json.Unmarshal(data, &config); err != nil {
		return fail(fmt.Errorf("decode init config: %w", err))
	}
	if err = setupSandboxNetwork(config.Network); err != nil {
		return fail(err)
	}

	if err = setupSandbox(config); err != nil {
		return fail(err)
	}
	if _, err = fmt.Fprintln(status, "READY"); err != nil {
		return fail(fmt.Errorf("report ready: %w", err))
	}
	_ = status.Close()
	return runTarget(config)
}

func setupSandboxNetwork(config *bridgeNetworkConfig) error {
	if config == nil {
		return nil
	}
	ip, err := findNetworkTool("ip")
	if err != nil {
		return fmt.Errorf("configure sandbox network: %w", err)
	}
	address := fmt.Sprintf("%s/%d", config.Address, config.PrefixLen)
	commands := make([][]string, 0, 5)
	if config.Peer != "" && config.Peer != config.Interface {
		commands = append(commands, []string{"link", "set", config.Peer, "name", config.Interface})
	}
	commands = append(commands,
		[]string{"link", "set", "lo", "up"},
		[]string{"addr", "replace", address, "dev", config.Interface},
		[]string{"link", "set", config.Interface, "up"},
		[]string{"route", "replace", "default", "via", config.Gateway, "dev", config.Interface},
	)
	for _, args := range commands {
		output, runErr := exec.Command(ip, args...).CombinedOutput()
		if runErr != nil {
			message := strings.TrimSpace(string(output))
			if message == "" {
				message = runErr.Error()
			}
			return fmt.Errorf("sandbox network %s: %s", strings.Join(args, " "), message)
		}
	}
	return nil
}

func setupSandbox(config initConfig) error {
	// Do not leak mounts back into the worker's namespace.
	if err := unix.Mount("", "/", "", unix.MS_REC|unix.MS_PRIVATE, ""); err != nil {
		return fmt.Errorf("make / private: %w", err)
	}
	if err := mountOverlay(config); err != nil {
		return err
	}
	if err := setupMounts(config); err != nil {
		return err
	}
	if err := setupProc(config.Merged); err != nil {
		return err
	}
	setupDevices(config.Merged)
	if err := unix.Sethostname([]byte(truncateHostname(config.SessionID))); err != nil {
		return fmt.Errorf("set hostname: %w", err)
	}

	pivot := filepath.Join(config.Merged, ".pivot")
	if err := os.MkdirAll(pivot, 0o700); err != nil {
		return err
	}
	if err := unix.PivotRoot(config.Merged, pivot); err != nil {
		return fmt.Errorf("pivot_root: %w", err)
	}
	if err := os.Chdir("/"); err != nil {
		return fmt.Errorf("chdir /: %w", err)
	}
	_ = unix.Unmount("/.pivot", unix.MNT_DETACH)
	_ = os.Remove("/.pivot")
	if err := os.Chdir(config.WorkDir); err != nil {
		return fmt.Errorf("chdir %s: %w", config.WorkDir, err)
	}
	return nil
}

func mountOverlay(config initConfig) error {
	options := fmt.Sprintf("lowerdir=%s,upperdir=%s,workdir=%s",
		config.RootFS, config.Upper, config.Work)
	err := unix.Mount("overlay", config.Merged, "overlay", 0, options)
	if err == nil {
		return nil
	}
	if config.UserNamespace {
		// Unprivileged overlayfs (Linux >= 5.11) requires userxattr.
		second := unix.Mount("overlay", config.Merged, "overlay", 0, options+",userxattr")
		if second == nil {
			return nil
		}
		return fmt.Errorf("mount overlay: %v (with userxattr: %v)", err, second)
	}
	return fmt.Errorf("mount overlay: %w", err)
}

func setupMounts(config initConfig) error {
	for _, mount := range config.Mounts {
		relative, err := containerPath(mount.Target)
		if err != nil {
			return err
		}
		source, err := os.Stat(mount.Source)
		if err != nil {
			return fmt.Errorf("mount source %s: %w", mount.Source, err)
		}
		target := filepath.Join(config.Merged, filepath.FromSlash(relative))
		target, err = resolveMountTarget(config.Merged, target)
		if err != nil {
			return fmt.Errorf("resolve mount target %s: %w", mount.Target, err)
		}
		if source.IsDir() {
			if err = os.MkdirAll(target, 0o755); err != nil {
				return fmt.Errorf("prepare mount target %s: %w", mount.Target, err)
			}
		} else {
			if err = os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
				return fmt.Errorf("prepare mount target %s: %w", mount.Target, err)
			}
			if _, err = os.Stat(target); errors.Is(err, os.ErrNotExist) {
				file, createErr := os.OpenFile(target, os.O_CREATE|os.O_WRONLY, 0o644)
				if createErr != nil {
					return fmt.Errorf("prepare mount target %s: %w", mount.Target, createErr)
				}
				_ = file.Close()
			}
		}
		if err = unix.Mount(mount.Source, target, "", unix.MS_BIND|unix.MS_REC, ""); err != nil {
			return fmt.Errorf("bind %s to %s: %w", mount.Source, mount.Target, err)
		}
		if mount.ReadOnly {
			if err = unix.Mount("", target, "",
				unix.MS_BIND|unix.MS_REMOUNT|unix.MS_RDONLY, ""); err != nil {
				return fmt.Errorf("remount %s read-only: %w", mount.Target, err)
			}
		}
	}
	return nil
}

// resolveMountTarget follows symlinks inside the merged root instead of the
// host root. Single-file mounts commonly target /etc/resolv.conf, which is a
// symlink to a path such as /run/systemd/resolve/resolv.conf. The parent /etc
// mount may already be read-only, so replace the final path rather than trying
// to remove the symlink.
func resolveMountTarget(merged, target string) (string, error) {
	current := target
	for range 8 {
		info, err := os.Lstat(current)
		if errors.Is(err, os.ErrNotExist) {
			return current, nil
		}
		if err != nil {
			return "", err
		}
		if info.Mode()&os.ModeSymlink == 0 {
			return current, nil
		}
		link, err := os.Readlink(current)
		if err != nil {
			return "", err
		}
		var next string
		if filepath.IsAbs(link) {
			next = filepath.Join(merged, filepath.FromSlash(strings.TrimPrefix(link, "/")))
		} else {
			next = filepath.Join(filepath.Dir(current), link)
		}
		next = filepath.Clean(next)
		relative, err := filepath.Rel(merged, next)
		if err != nil || relative == ".." || strings.HasPrefix(relative, ".."+string(os.PathSeparator)) {
			return "", fmt.Errorf("symlink %s escapes the merged root", current)
		}
		if next == current {
			return "", fmt.Errorf("symlink loop at %s", current)
		}
		current = next
	}
	return "", fmt.Errorf("too many symlinks while resolving %s", target)
}

func setupProc(merged string) error {
	proc := filepath.Join(merged, "proc")
	if err := os.MkdirAll(proc, 0o555); err != nil {
		return err
	}
	if err := unix.Mount("proc", proc, "proc",
		unix.MS_NOSUID|unix.MS_NOEXEC|unix.MS_NODEV, ""); err != nil {
		return fmt.Errorf("mount /proc: %w", err)
	}
	return nil
}

func setupDevices(merged string) {
	dev := filepath.Join(merged, "dev")
	if err := os.MkdirAll(dev, 0o755); err != nil {
		return
	}
	for _, name := range []string{"null", "zero", "full", "random", "urandom", "tty"} {
		source := "/dev/" + name
		if _, err := os.Stat(source); err != nil {
			continue
		}
		target := filepath.Join(dev, name)
		if _, err := os.Stat(target); errors.Is(err, os.ErrNotExist) {
			file, err := os.OpenFile(target, os.O_CREATE|os.O_WRONLY, 0o666)
			if err != nil {
				continue
			}
			_ = file.Close()
		}
		_ = unix.Mount(source, target, "", unix.MS_BIND, "")
	}

	pts := filepath.Join(dev, "pts")
	if err := os.MkdirAll(pts, 0o755); err == nil {
		if err = unix.Mount("devpts", pts, "devpts", 0,
			"newinstance,ptmxmode=0666,mode=0620"); err == nil {
			_ = os.Remove(filepath.Join(dev, "ptmx"))
			_ = os.Symlink("pts/ptmx", filepath.Join(dev, "ptmx"))
		}
	}

	shm := filepath.Join(dev, "shm")
	if err := os.MkdirAll(shm, 0o1777); err == nil {
		_ = unix.Mount("tmpfs", shm, "tmpfs",
			unix.MS_NOSUID|unix.MS_NODEV, "size=64m,mode=1777")
	}
}

func truncateHostname(name string) string {
	const max = 63
	if len(name) > max {
		return name[:max]
	}
	return name
}

func runTarget(config initConfig) int {
	environment := buildEnvironment(config.Env)
	pathValue := ""
	for _, pair := range environment {
		if strings.HasPrefix(pair, "PATH=") {
			pathValue = strings.TrimPrefix(pair, "PATH=")
		}
	}
	binary, err := lookPathIn(config.Command[0], pathValue)
	if err != nil {
		fmt.Fprintf(os.Stderr, "trailrig-init: %v\n", err)
		return 127
	}

	command := exec.Command(binary, config.Command[1:]...)
	command.Env = environment
	command.Dir = config.WorkDir
	command.Stdin = os.Stdin
	command.Stdout = os.Stdout
	command.Stderr = os.Stderr
	command.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}

	if err = dropPrivileges(); err != nil {
		fmt.Fprintf(os.Stderr, "trailrig-init: %v\n", err)
		return 127
	}
	if err = command.Start(); err != nil {
		fmt.Fprintf(os.Stderr, "trailrig-init: start harness: %v\n", err)
		return 127
	}

	signals := make(chan os.Signal, 8)
	signal.Notify(signals, syscall.SIGTERM, syscall.SIGINT, syscall.SIGHUP, syscall.SIGQUIT)
	done := make(chan struct{})
	go func() {
		for {
			select {
			case received := <-signals:
				if value, ok := received.(syscall.Signal); ok {
					_ = syscall.Kill(-command.Process.Pid, value)
				}
			case <-done:
				return
			}
		}
	}()

	waitErr := command.Wait()
	close(done)
	signal.Stop(signals)
	return exitCode(waitErr)
}

func buildEnvironment(overrides map[string]string) []string {
	environment := map[string]string{
		"PATH":   defaultPath,
		"HOME":   "/root",
		"TMPDIR": "/tmp",
		"LANG":   "C.UTF-8",
	}
	for key, value := range overrides {
		if key == "" || strings.ContainsRune(key, '=') || strings.ContainsRune(key, 0) {
			continue
		}
		environment[key] = value
	}
	keys := make([]string, 0, len(environment))
	for key := range environment {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	result := make([]string, 0, len(keys))
	for _, key := range keys {
		result = append(result, key+"="+environment[key])
	}
	return result
}

func dropPrivileges() error {
	// Ambient and bounding sets must be cleared while CAP_SETPCAP is present.
	_ = unix.Prctl(unix.PR_CAP_AMBIENT, unix.PR_CAP_AMBIENT_CLEAR_ALL, 0, 0, 0)
	if data, err := os.ReadFile("/proc/sys/kernel/cap_last_cap"); err == nil {
		if last, parseErr := strconv.Atoi(strings.TrimSpace(string(data))); parseErr == nil {
			for capability := 0; capability <= last; capability++ {
				_ = unix.Prctl(unix.PR_CAPBSET_DROP, uintptr(capability), 0, 0, 0)
			}
		}
	}
	header := unix.CapUserHeader{Version: unix.LINUX_CAPABILITY_VERSION_3}
	var capabilityData [2]unix.CapUserData
	if err := unix.Capset(&header, &capabilityData[0]); err != nil {
		return fmt.Errorf("clear capabilities: %w", err)
	}
	if err := unix.Prctl(unix.PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0); err != nil {
		return fmt.Errorf("set no_new_privs: %w", err)
	}
	_ = unix.Setrlimit(unix.RLIMIT_CORE, &unix.Rlimit{Cur: 0, Max: 0})
	_ = unix.Setrlimit(unix.RLIMIT_NOFILE, &unix.Rlimit{Cur: 4096, Max: 4096})
	return nil
}
