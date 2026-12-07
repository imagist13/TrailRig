//go:build linux

package runtime

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"github.com/trailrig/trailrig/go/internal/image"
	"golang.org/x/sys/unix"
)

const initArg = "__trailrig_init"

// Options configures a Runtime.
type Options struct {
	StateDir       string
	Images         *image.Store
	UserNamespace  bool
	RunUID         int
	RunGID         int
	CgroupRoot     string
	Logger         *slog.Logger
	OutputLimit    int64
	InitExecutable string
	BridgeName     string
	BridgeCIDR     string
}

// Runtime creates and destroys sandboxes.
type Runtime struct {
	stateDir    string
	sessionsDir string
	cgroupRoot  string
	initExec    string
	images      *image.Store
	userns      bool
	runUID      int
	runGID      int
	logger      *slog.Logger
	outputLimit int
	network     *bridgeNetwork
	// newLimiter is swapped out by tests that run without cgroup v2.
	newLimiter func(root, name string, limits Limits) (cgroupLimiter, error)
}

// New validates the host and prepares the runtime state directories.
func New(options Options) (*Runtime, error) {
	if options.StateDir == "" {
		return nil, errors.New("runtime state dir is required")
	}
	if os.Geteuid() != 0 {
		return nil, errors.New("trailrig runtime requires root on Linux; " +
			"rootless cgroup delegation is not part of M1")
	}
	stateDir, err := filepath.Abs(options.StateDir)
	if err != nil {
		return nil, err
	}
	// Overlay mount options are comma- and colon-separated; these characters
	// in the state path would corrupt the lowerdir/upperdir parameters.
	if strings.ContainsAny(stateDir, ",:") {
		return nil, errors.New("runtime state dir must not contain ',' or ':'")
	}
	sessionsDir := filepath.Join(stateDir, "runtime-sessions")
	if err = os.MkdirAll(sessionsDir, 0o755); err != nil {
		return nil, err
	}

	runUID, runGID := options.RunUID, options.RunGID
	if options.UserNamespace {
		if runUID == 0 {
			runUID = 65534
		}
		if runGID == 0 {
			runGID = 65534
		}
		if runUID == 0 {
			return nil, errors.New("user namespaces require a non-root RunUID")
		}
	} else {
		runUID, runGID = 0, 0
	}

	logger := options.Logger
	if logger == nil {
		logger = slog.Default()
	}
	initExecutable := options.InitExecutable
	if initExecutable == "" {
		if initExecutable, err = os.Executable(); err != nil {
			return nil, err
		}
	}
	cgroupRoot := options.CgroupRoot
	if cgroupRoot == "" {
		cgroupRoot = "/sys/fs/cgroup"
	}
	outputLimit := int(options.OutputLimit)
	if outputLimit <= 0 {
		outputLimit = 1 << 20
	}

	images := options.Images
	if images == nil {
		var chown *image.Chown
		if options.UserNamespace {
			chown = &image.Chown{UID: runUID, GID: runGID}
		}
		if images, err = image.New(filepath.Join(stateDir, "images"), image.Options{
			Chown:  chown,
			Logger: logger,
		}); err != nil {
			return nil, err
		}
	}
	network, err := newBridgeNetwork(
		stateDir,
		options.BridgeName,
		options.BridgeCIDR,
		logger,
	)
	if err != nil {
		return nil, err
	}

	return &Runtime{
		stateDir:    stateDir,
		sessionsDir: sessionsDir,
		cgroupRoot:  cgroupRoot,
		initExec:    initExecutable,
		images:      images,
		userns:      options.UserNamespace,
		runUID:      runUID,
		runGID:      runGID,
		logger:      logger,
		outputLimit: outputLimit,
		network:     network,
		newLimiter: func(root, name string, limits Limits) (cgroupLimiter, error) {
			return newCgroup(root, name, limits)
		},
	}, nil
}

// Images exposes the runtime's image store.
func (r *Runtime) Images() *image.Store {
	return r.images
}

// GCNetwork removes stale bridge sessions, leases, and managed firewall rules.
// It refuses to remove resources belonging to a live worker process.
func (r *Runtime) GCNetwork() error {
	return r.network.GC()
}

// Run pulls the image, prepares a session overlay, executes the command, and
// removes the session unless KeepSession is set.
func (r *Runtime) Run(ctx context.Context, spec Spec) (Result, error) {
	if err := spec.validate(); err != nil {
		return Result{}, err
	}
	spec.applyDefaults()
	var networkLease *bridgeLease
	if spec.Network == "bridge" {
		var err error
		networkLease, err = r.network.acquire(spec.Env)
		if err != nil {
			return Result{}, fmt.Errorf("prepare bridge network: %w", err)
		}
		defer func() {
			if err := networkLease.Close(); err != nil {
				r.logger.Warn("failed to clean up bridge network",
					"session", spec.Name, "error", err)
			}
		}()
	}

	rootfs := spec.RootFS
	if rootfs == "" {
		pulled, err := r.images.Pull(ctx, spec.Image)
		if err != nil {
			return Result{}, err
		}
		rootfs = pulled.RootFS
	} else if info, err := os.Stat(rootfs); err != nil || !info.IsDir() {
		if err == nil {
			err = errors.New("not a directory")
		}
		return Result{}, fmt.Errorf("rootfs %s: %w", rootfs, err)
	}

	sessionID, err := randomID()
	if err != nil {
		return Result{}, err
	}
	name := safeToken(spec.Name)
	sessionDir := filepath.Join(r.sessionsDir, name+"-"+sessionID)
	upper := filepath.Join(sessionDir, "upper")
	work := filepath.Join(sessionDir, "work")
	merged := filepath.Join(sessionDir, "merged")
	for _, directory := range []string{sessionDir, upper, work, merged} {
		if err = os.MkdirAll(directory, 0o755); err != nil {
			return Result{}, err
		}
	}
	if r.userns {
		for _, directory := range []string{upper, work, merged} {
			if err = os.Chown(directory, r.runUID, r.runGID); err != nil {
				_ = os.RemoveAll(sessionDir)
				return Result{}, err
			}
		}
	}

	cleanupSession := func() {
		if spec.KeepSession {
			return
		}
		if err := os.RemoveAll(sessionDir); err != nil {
			r.logger.Warn("failed to remove runtime session",
				"session", sessionDir, "error", err)
		}
	}

	mounts := append([]Mount(nil), spec.Mounts...)
	if spec.Workspace != "" {
		if err = os.MkdirAll(spec.Workspace, 0o755); err != nil {
			cleanupSession()
			return Result{}, err
		}
		if r.userns {
			if err = os.Chown(spec.Workspace, r.runUID, r.runGID); err != nil {
				cleanupSession()
				return Result{}, err
			}
		}
		mounts = append(mounts, Mount{Source: spec.Workspace, Target: "/workspace"})
	}

	if err = writeInjectedFiles(upper, spec.Files, r.runUID, r.runGID, r.userns); err != nil {
		cleanupSession()
		return Result{}, err
	}
	// The working directory may not exist in a bare rootfs; create it in the
	// writable layer so init can chdir into it.
	if err = ensureContainerDirectory(upper, spec.WorkDir, r.runUID, r.runGID, r.userns); err != nil {
		cleanupSession()
		return Result{}, err
	}
	var networkConfig *bridgeNetworkConfig
	if networkLease != nil {
		resolver, resolverErr := r.network.resolverContent()
		if resolverErr != nil {
			cleanupSession()
			return Result{}, resolverErr
		}
		resolverPath := filepath.Join(sessionDir, "resolv.conf")
		if err = os.WriteFile(resolverPath, resolver, 0o644); err != nil {
			cleanupSession()
			return Result{}, fmt.Errorf("write sandbox resolver: %w", err)
		}
		mounts = append(mounts, Mount{
			Source:   resolverPath,
			Target:   "/etc/resolv.conf",
			ReadOnly: true,
		})
		config := networkLease.config()
		networkConfig = &config
	}

	config := initConfig{
		SessionID:     name + "-" + sessionID,
		RootFS:        rootfs,
		Upper:         upper,
		Work:          work,
		Merged:        merged,
		Mounts:        mounts,
		WorkDir:       spec.WorkDir,
		Command:       spec.Command,
		Env:           spec.Env,
		UserNamespace: r.userns,
		Network:       networkConfig,
	}
	configData, err := json.Marshal(config)
	if err != nil {
		cleanupSession()
		return Result{}, err
	}
	configPath := filepath.Join(sessionDir, "init.json")
	if err = os.WriteFile(configPath, configData, 0o600); err != nil {
		cleanupSession()
		return Result{}, err
	}
	if r.userns {
		// Inside the user namespace host root is unmapped, so init must own
		// the config file to be able to read it.
		if err = os.Chown(configPath, r.runUID, r.runGID); err != nil {
			cleanupSession()
			return Result{}, err
		}
	}

	result, err := r.execute(ctx, spec, sessionDir, configPath, networkLease)
	if err != nil {
		cleanupSession()
		return result, err
	}
	if spec.KeepSession {
		result.SessionDir = sessionDir
	} else {
		cleanupSession()
	}
	return result, nil
}

func (r *Runtime) execute(
	ctx context.Context,
	spec Spec,
	sessionDir, configPath string,
	networkLease *bridgeLease,
) (Result, error) {
	started := time.Now()
	runContext, cancel := context.WithTimeout(ctx, time.Duration(spec.TimeoutSeconds)*time.Second)
	defer cancel()

	controlReader, controlWriter, err := os.Pipe()
	if err != nil {
		return Result{}, err
	}
	statusReader, statusWriter, err := os.Pipe()
	if err != nil {
		controlReader.Close()
		controlWriter.Close()
		return Result{}, err
	}
	defer controlReader.Close()
	defer controlWriter.Close()
	defer statusReader.Close()
	defer statusWriter.Close()

	stdout := newCappedBuffer(r.outputLimit)
	stderr := newCappedBuffer(r.outputLimit)

	command := exec.Command(r.initExec, initArg)
	command.Env = []string{"TRAILRIG_INIT_CONFIG=" + configPath}
	command.Stdout = stdout
	command.Stderr = stderr
	command.ExtraFiles = []*os.File{controlReader, statusWriter}
	cloneflags := uintptr(unix.CLONE_NEWNS | unix.CLONE_NEWPID | unix.CLONE_NEWUTS | unix.CLONE_NEWIPC)
	if spec.Network == "none" || spec.Network == "bridge" {
		// An empty network namespace has only a down loopback interface. A
		// bridge namespace is the same initially, then receives a veth after
		// the init process is visible to the parent.
		cloneflags |= uintptr(unix.CLONE_NEWNET)
	}
	command.SysProcAttr = &syscall.SysProcAttr{
		Cloneflags: cloneflags,
		Pdeathsig:  syscall.SIGKILL,
	}
	if r.userns {
		command.SysProcAttr.Cloneflags |= uintptr(unix.CLONE_NEWUSER)
		command.SysProcAttr.UidMappings = []syscall.SysProcIDMap{
			{ContainerID: 0, HostID: r.runUID, Size: 1},
		}
		command.SysProcAttr.GidMappings = []syscall.SysProcIDMap{
			{ContainerID: 0, HostID: r.runGID, Size: 1},
		}
		command.SysProcAttr.GidMappingsEnableSetgroups = false
		// The worker runs as host root, which is not mapped in the namespace.
		// Switch the init process to container uid 0, i.e. the mapped
		// unprivileged host uid, before it execs.
		command.SysProcAttr.Credential = &syscall.Credential{Uid: 0, Gid: 0}
	}

	if err = command.Start(); err != nil {
		return Result{}, fmt.Errorf("start sandbox init: %w", err)
	}
	_ = controlReader.Close()
	_ = statusWriter.Close()

	failure := func(stage string, cause error) (Result, error) {
		_ = controlWriter.Close()
		_ = command.Process.Kill()
		_ = command.Wait()
		return Result{
			ExitCode:   -1,
			Stdout:     stdout.String(),
			Stderr:     stderr.String(),
			DurationMS: time.Since(started).Milliseconds(),
		}, fmt.Errorf("%s: %w", stage, cause)
	}
	if networkLease != nil {
		if err = networkLease.attach(command.Process.Pid); err != nil {
			return failure("attach bridge network", err)
		}
	}

	group, err := r.newLimiter(r.cgroupRoot, filepath.Base(sessionDir), spec.Limits)
	if err != nil {
		return failure("create cgroup", err)
	}
	defer group.Remove()
	if err = group.Add(command.Process.Pid); err != nil {
		return failure("join cgroup", err)
	}
	if _, err = controlWriter.Write([]byte{1}); err != nil {
		return failure("release sandbox init", err)
	}
	_ = controlWriter.Close()

	ready := make(chan error, 1)
	go func() {
		line, readErr := bufio.NewReader(statusReader).ReadString('\n')
		if readErr != nil {
			ready <- fmt.Errorf("sandbox init exited before setup: %w", readErr)
			return
		}
		line = strings.TrimSpace(line)
		switch {
		case line == "READY":
			ready <- nil
		case strings.HasPrefix(line, "ERROR "):
			ready <- errors.New(strings.TrimPrefix(line, "ERROR "))
		default:
			ready <- fmt.Errorf("unexpected sandbox init status %q", line)
		}
	}()

	select {
	case setupErr := <-ready:
		if setupErr != nil {
			killSandbox(group, command)
			_ = command.Wait()
			return Result{
				ExitCode:   -1,
				Stdout:     stdout.String(),
				Stderr:     stderr.String(),
				DurationMS: time.Since(started).Milliseconds(),
			}, fmt.Errorf("sandbox setup: %w", setupErr)
		}
	case <-runContext.Done():
		killSandbox(group, command)
		_ = command.Wait()
		result := Result{
			ExitCode:   -1,
			Stdout:     stdout.String(),
			Stderr:     stderr.String(),
			DurationMS: time.Since(started).Milliseconds(),
		}
		if errors.Is(runContext.Err(), context.DeadlineExceeded) {
			result.TimedOut = true
			return result, nil
		}
		return result, ctx.Err()
	}

	waited := make(chan error, 1)
	go func() { waited <- command.Wait() }()

	var waitErr error
	timedOut := false
	select {
	case waitErr = <-waited:
	case <-runContext.Done():
		killSandbox(group, command)
		waitErr = <-waited
		if errors.Is(runContext.Err(), context.DeadlineExceeded) {
			timedOut = true
		} else {
			result := Result{
				ExitCode:   -1,
				Stdout:     stdout.String(),
				Stderr:     stderr.String(),
				DurationMS: time.Since(started).Milliseconds(),
			}
			return result, ctx.Err()
		}
	}

	result := Result{
		ExitCode:   exitCode(waitErr),
		TimedOut:   timedOut,
		OOMKilled:  group.OOMKilled(),
		Stdout:     stdout.String(),
		Stderr:     stderr.String(),
		DurationMS: time.Since(started).Milliseconds(),
	}
	if timedOut {
		result.ExitCode = -1
	}
	return result, nil
}

// killSandbox tears down both the cgroup and the sandbox init. Killing init is
// the fallback for hosts where cgroup limits are delegated or absent: init is
// PID 1 in the sandbox's PID namespace, so the kernel kills every container
// process when it exits.
func killSandbox(group cgroupLimiter, command *exec.Cmd) {
	group.Kill()
	if command.Process != nil {
		_ = command.Process.Kill()
	}
}

func exitCode(err error) int {
	if err == nil {
		return 0
	}
	var exitErr *exec.ExitError
	if errors.As(err, &exitErr) {
		status, ok := exitErr.Sys().(syscall.WaitStatus)
		if !ok {
			return 1
		}
		if status.Signaled() {
			return 128 + int(status.Signal())
		}
		return status.ExitStatus()
	}
	return 1
}

func ensureContainerDirectory(upper, target string, uid, gid int, chown bool) error {
	if target == "/" {
		return nil
	}
	relative, err := containerPath(target)
	if err != nil {
		return err
	}
	hostPath := filepath.Join(upper, filepath.FromSlash(relative))
	if err = os.MkdirAll(hostPath, 0o755); err != nil {
		return err
	}
	if chown {
		return chownChain(upper, hostPath, uid, gid)
	}
	return nil
}

func writeInjectedFiles(upper string, files map[string]string, uid, gid int, chown bool) error {
	for target, content := range files {
		relative, err := containerPath(target)
		if err != nil {
			return err
		}
		hostPath := filepath.Join(upper, filepath.FromSlash(relative))
		directory := filepath.Dir(hostPath)
		if err = os.MkdirAll(directory, 0o755); err != nil {
			return err
		}
		if chown {
			if err = chownChain(upper, directory, uid, gid); err != nil {
				return err
			}
		}
		if err = os.WriteFile(hostPath, []byte(content), 0o644); err != nil {
			return err
		}
		if chown {
			if err = os.Chown(hostPath, uid, gid); err != nil {
				return err
			}
		}
	}
	return nil
}

// chownChain gives every directory between root and target to uid/gid. In a
// user namespace, host root is unmapped, so intermediate directories created
// by this root process would otherwise be untraversable from the container.
func chownChain(root, target string, uid, gid int) error {
	relative, err := filepath.Rel(root, target)
	if err != nil {
		return err
	}
	current := root
	for _, part := range strings.Split(relative, string(os.PathSeparator)) {
		if part == "" || part == "." {
			continue
		}
		current = filepath.Join(current, part)
		if err = os.Chown(current, uid, gid); err != nil {
			return err
		}
	}
	return nil
}
