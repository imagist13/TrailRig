//go:build !linux

package runtime

import (
	"context"
	"errors"
	"log/slog"

	"github.com/trailrig/trailrig/go/internal/image"
)

// ErrUnsupported is returned when the sandbox is used off Linux.
var ErrUnsupported = errors.New("the trailrig sandbox runtime requires Linux")

// Options mirrors the Linux configuration so callers build on every platform.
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

// Runtime is unavailable off Linux.
type Runtime struct{}

// New always fails off Linux.
func New(Options) (*Runtime, error) {
	return nil, ErrUnsupported
}

// Run always fails off Linux.
func (r *Runtime) Run(context.Context, Spec) (Result, error) {
	return Result{}, ErrUnsupported
}

// Images is unavailable off Linux.
func (r *Runtime) Images() *image.Store {
	return nil
}

// GCNetwork is unavailable off Linux.
func (r *Runtime) GCNetwork() error {
	return ErrUnsupported
}

// MaybeRunInit is never active off Linux.
func MaybeRunInit() bool {
	return false
}
