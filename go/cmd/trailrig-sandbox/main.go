// Command trailrig-sandbox pulls images and runs commands inside the TrailRig
// Linux sandbox runtime. It does not use a container daemon.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/trailrig/trailrig/go/internal/image"
	"github.com/trailrig/trailrig/go/internal/runtime"
)

func main() {
	runtime.MaybeRunInit()
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "trailrig-sandbox: %v\n", err)
		os.Exit(1)
	}
}

func run() error {
	if len(os.Args) < 2 {
		return errors.New("usage: trailrig-sandbox <run|pull|import|gc> [flags]")
	}
	switch os.Args[1] {
	case "run":
		return runCommand(os.Args[2:])
	case "pull":
		return pullCommand(os.Args[2:])
	case "import":
		return importCommand(os.Args[2:])
	case "gc":
		return gcCommand(os.Args[2:])
	default:
		return fmt.Errorf("unknown command %q", os.Args[1])
	}
}

func runCommand(args []string) error {
	flags := flag.NewFlagSet("run", flag.ExitOnError)
	specPath := flags.String("spec", "-", "spec JSON file, or - for stdin")
	stateDir := flags.String("state-dir", defaultStateDir(), "runtime state directory")
	userns := flags.Bool("userns", false, "map container root to an unprivileged host user")
	runUID := flags.Int("run-uid", 0, "host uid for container root (user namespace mode)")
	runGID := flags.Int("run-gid", 0, "host gid for container root (user namespace mode)")
	cgroupRoot := flags.String("cgroup-root", "/sys/fs/cgroup", "cgroup v2 mount")
	outputLimit := flags.Int64("output-limit", 1<<20, "bytes captured per stream")
	bridgeName := flags.String("bridge-name", "trailrig0", "host bridge for bridge network sessions")
	bridgeCIDR := flags.String("bridge-cidr", "10.213.0.0/16", "IPv4 subnet allocated to bridge sessions")
	if err := flags.Parse(args); err != nil {
		return err
	}

	data, err := readSpec(*specPath)
	if err != nil {
		return err
	}
	var spec runtime.Spec
	if err = json.Unmarshal(data, &spec); err != nil {
		return fmt.Errorf("decode spec: %w", err)
	}

	sandbox, err := runtime.New(runtime.Options{
		StateDir:      *stateDir,
		UserNamespace: *userns,
		RunUID:        *runUID,
		RunGID:        *runGID,
		CgroupRoot:    *cgroupRoot,
		OutputLimit:   *outputLimit,
		BridgeName:    *bridgeName,
		BridgeCIDR:    *bridgeCIDR,
	})
	if err != nil {
		return err
	}
	result, err := sandbox.Run(context.Background(), spec)
	encoder := json.NewEncoder(os.Stdout)
	encoder.SetIndent("", "  ")
	_ = encoder.Encode(result)
	return err
}

func gcCommand(args []string) error {
	flags := flag.NewFlagSet("gc", flag.ExitOnError)
	stateDir := flags.String("state-dir", defaultStateDir(), "runtime state directory")
	bridgeName := flags.String("bridge-name", "trailrig0", "host bridge for bridge network sessions")
	bridgeCIDR := flags.String("bridge-cidr", "10.213.0.0/16", "IPv4 subnet allocated to bridge sessions")
	if err := flags.Parse(args); err != nil {
		return err
	}
	sandbox, err := runtime.New(runtime.Options{
		StateDir:   *stateDir,
		BridgeName: *bridgeName,
		BridgeCIDR: *bridgeCIDR,
	})
	if err != nil {
		return err
	}
	if err = sandbox.GCNetwork(); err != nil {
		return err
	}
	return writeJSON(map[string]string{"status": "clean"})
}

func pullCommand(args []string) error {
	flags := flag.NewFlagSet("pull", flag.ExitOnError)
	stateDir := flags.String("state-dir", defaultStateDir(), "image cache directory")
	userns := flags.Bool("userns", false, "own extracted files for a user namespace")
	runUID := flags.Int("run-uid", 65534, "owner uid for extracted files")
	runGID := flags.Int("run-gid", 65534, "owner gid for extracted files")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if flags.NArg() != 1 {
		return errors.New("usage: trailrig-sandbox pull <reference>")
	}
	store, err := openImageStore(*stateDir, *userns, *runUID, *runGID)
	if err != nil {
		return err
	}
	pulled, err := store.Pull(context.Background(), flags.Arg(0))
	if err != nil {
		return err
	}
	return writeJSON(pulled)
}

func importCommand(args []string) error {
	flags := flag.NewFlagSet("import", flag.ExitOnError)
	stateDir := flags.String("state-dir", defaultStateDir(), "image cache directory")
	reference := flags.String("ref", "", "local image reference")
	rootfs := flags.String("rootfs", "", "directory containing the root filesystem")
	userns := flags.Bool("userns", false, "own imported files for a user namespace")
	runUID := flags.Int("run-uid", 65534, "owner uid for imported files")
	runGID := flags.Int("run-gid", 65534, "owner gid for imported files")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if *reference == "" || *rootfs == "" {
		return errors.New("usage: trailrig-sandbox import --ref <ref> --rootfs <dir>")
	}
	store, err := openImageStore(*stateDir, *userns, *runUID, *runGID)
	if err != nil {
		return err
	}
	imported, err := store.Import(context.Background(), *reference, *rootfs)
	if err != nil {
		return err
	}
	return writeJSON(imported)
}

func openImageStore(dir string, userns bool, uid, gid int) (*image.Store, error) {
	options := image.Options{}
	if userns {
		options.Chown = &image.Chown{UID: uid, GID: gid}
	}
	return image.New(dir, options)
}

func readSpec(path string) ([]byte, error) {
	if path == "-" {
		return io.ReadAll(os.Stdin)
	}
	return os.ReadFile(path)
}

func writeJSON(value any) error {
	encoder := json.NewEncoder(os.Stdout)
	encoder.SetIndent("", "  ")
	return encoder.Encode(value)
}

func defaultStateDir() string {
	home, err := os.UserHomeDir()
	if err != nil {
		return ".trailrig"
	}
	return filepath.Join(home, ".trailrig")
}
