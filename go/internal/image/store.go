// Package image pulls and caches container images as flat root filesystems.
//
// The runtime never needs a container daemon: it mounts a cached rootfs as the
// read-only lower layer of a per-session overlay. Images are pulled with
// go-containerregistry and flattened with mutate.Extract, which applies layer
// whiteouts while streaming a single tar.
package image

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/google/go-containerregistry/pkg/authn"
	"github.com/google/go-containerregistry/pkg/name"
	"github.com/google/go-containerregistry/pkg/v1/mutate"
	"github.com/google/go-containerregistry/pkg/v1/remote"
)

const (
	imagesDir = "images"
	mirrorDir = "mirrors"
	tmpDir    = "tmp"
)

// Chown describes the identity that owns extracted rootfs files.
//
// The sandbox maps container root to this unprivileged host user. Files owned
// by the same host user are therefore owned by root inside the container.
type Chown struct {
	UID int
	GID int
}

// Options configures an image store.
type Options struct {
	Chown    *Chown
	Keychain authn.Keychain
	Logger   *slog.Logger
}

// Image is a cached, flattened root filesystem.
type Image struct {
	Reference string `json:"reference"`
	Digest    string `json:"digest"`
	RootFS    string `json:"rootfs"`
}

// Store is a digest-addressed image cache.
type Store struct {
	root     string
	chown    *Chown
	keychain authn.Keychain
	logger   *slog.Logger
	mu       sync.Mutex
}

// New creates an image store rooted at dir.
func New(dir string, options Options) (*Store, error) {
	for _, sub := range []string{imagesDir, mirrorDir, tmpDir} {
		if err := os.MkdirAll(filepath.Join(dir, sub), 0o755); err != nil {
			return nil, err
		}
	}
	keychain := options.Keychain
	if keychain == nil {
		keychain = authn.DefaultKeychain
	}
	logger := options.Logger
	if logger == nil {
		logger = slog.Default()
	}
	return &Store{
		root:     dir,
		chown:    options.Chown,
		keychain: keychain,
		logger:   logger,
	}, nil
}

// Pull resolves a reference and returns its flattened rootfs, downloading and
// extracting it on first use.
func (s *Store) Pull(ctx context.Context, reference string) (Image, error) {
	ref, err := name.ParseReference(reference, name.WeakValidation)
	if err != nil {
		return Image{}, fmt.Errorf("parse reference %q: %w", reference, err)
	}
	if cached, ok := s.localMirror(reference); ok {
		return cached, nil
	}
	if digest, ok := ref.(name.Digest); ok {
		if cached, ok := s.cached(digest.DigestStr()); ok {
			return cached, nil
		}
	}

	remoteImage, err := remote.Image(ref,
		remote.WithContext(ctx),
		remote.WithAuthFromKeychain(s.keychain),
	)
	if err != nil {
		return Image{}, fmt.Errorf("pull %s: %w", reference, err)
	}
	digest, err := remoteImage.Digest()
	if err != nil {
		return Image{}, fmt.Errorf("resolve digest for %s: %w", reference, err)
	}
	digestString := digest.String()
	if cached, ok := s.cached(digestString); ok {
		cached.Reference = reference
		return cached, nil
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	// Another goroutine may have extracted while this one waited.
	if cached, ok := s.cached(digestString); ok {
		cached.Reference = reference
		return cached, nil
	}

	layers := mutate.Extract(remoteImage)
	defer layers.Close()

	image, err := s.extract(ctx, reference, digestString, layers)
	if err != nil {
		return Image{}, err
	}
	s.logger.Info("cached image", "reference", reference, "digest", digestString)
	return image, nil
}

// Import registers an already-extracted rootfs under a local reference.
//
// It exists for tests and for locally built harness images so the vertical
// slice can run without contacting a registry. The synthetic digest is derived
// from the reference, so re-importing the same reference is a no-op unless the
// state directory is cleared.
func (s *Store) Import(ctx context.Context, reference, rootfs string) (Image, error) {
	if reference == "" {
		return Image{}, errors.New("reference is required")
	}
	info, err := os.Stat(rootfs)
	if err != nil {
		return Image{}, err
	}
	if !info.IsDir() {
		return Image{}, fmt.Errorf("%s is not a directory", rootfs)
	}
	if _, err = name.ParseReference(reference, name.WeakValidation); err != nil {
		return Image{}, fmt.Errorf("parse reference %q: %w", reference, err)
	}
	sum := sha256.Sum256([]byte("local\x00" + reference))
	digestString := "local-" + hex.EncodeToString(sum[:16])
	if cached, ok := s.cached(digestString); ok {
		cached.Reference = reference
		return cached, nil
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	if cached, ok := s.cached(digestString); ok {
		cached.Reference = reference
		return cached, nil
	}
	if err = ctx.Err(); err != nil {
		return Image{}, err
	}

	temp, err := os.MkdirTemp(filepath.Join(s.root, tmpDir), "import-")
	if err != nil {
		return Image{}, err
	}
	defer os.RemoveAll(temp)
	target := filepath.Join(temp, "rootfs")
	if err = copyTree(rootfs, target); err != nil {
		return Image{}, err
	}
	if s.chown != nil {
		if err = chownTree(target, s.chown.UID, s.chown.GID); err != nil {
			return Image{}, err
		}
	}
	return s.commit(temp, reference, digestString)
}

func (s *Store) extract(ctx context.Context, reference, digestString string, tarStream io.Reader) (Image, error) {
	temp, err := os.MkdirTemp(filepath.Join(s.root, tmpDir), "pull-")
	if err != nil {
		return Image{}, err
	}
	defer os.RemoveAll(temp)
	rootfs := filepath.Join(temp, "rootfs")
	if err = os.Mkdir(rootfs, 0o755); err != nil {
		return Image{}, err
	}
	chown := s.chown
	if err = ExtractTar(ctx, tarStream, rootfs, chown); err != nil {
		return Image{}, fmt.Errorf("unpack %s: %w", reference, err)
	}
	return s.commit(temp, reference, digestString)
}

// commit atomically publishes a finished rootfs directory.
func (s *Store) commit(temp, reference, digestString string) (Image, error) {
	manifest := Image{
		Reference: reference,
		Digest:    digestString,
		RootFS:    filepath.Join(imageDir(s.root, digestString), "rootfs"),
	}
	data, err := json.MarshalIndent(struct {
		Reference string `json:"reference"`
		Digest    string `json:"digest"`
		CreatedAt string `json:"created_at"`
	}{
		Reference: reference,
		Digest:    digestString,
		CreatedAt: time.Now().UTC().Format(time.RFC3339Nano),
	}, "", "  ")
	if err != nil {
		return Image{}, err
	}
	if err = os.WriteFile(filepath.Join(temp, "manifest.json"), data, 0o644); err != nil {
		return Image{}, err
	}

	target := imageDir(s.root, digestString)
	if _, err = os.Stat(target); err == nil {
		// A concurrent process won the race; its rootfs is equivalent.
		if cached, ok := s.cached(digestString); ok {
			cached.Reference = reference
			return cached, nil
		}
		return Image{}, fmt.Errorf("image path %s exists but is incomplete", target)
	}
	if err = os.Rename(temp, target); err != nil {
		if cached, ok := s.cached(digestString); ok {
			cached.Reference = reference
			return cached, nil
		}
		return Image{}, fmt.Errorf("publish image %s: %w", digestString, err)
	}
	if err = s.writeMirror(reference, manifest); err != nil {
		s.logger.Warn("failed to record local image reference",
			"reference", reference, "error", err)
	}
	return manifest, nil
}

func (s *Store) cached(digestString string) (Image, bool) {
	rootfs := filepath.Join(imageDir(s.root, digestString), "rootfs")
	info, err := os.Stat(rootfs)
	if err != nil || !info.IsDir() {
		return Image{}, false
	}
	reference := ""
	if data, err := os.ReadFile(filepath.Join(imageDir(s.root, digestString), "manifest.json")); err == nil {
		var manifest struct {
			Reference string `json:"reference"`
		}
		if json.Unmarshal(data, &manifest) == nil {
			reference = manifest.Reference
		}
	}
	return Image{Reference: reference, Digest: digestString, RootFS: rootfs}, true
}

func (s *Store) localMirror(reference string) (Image, bool) {
	data, err := os.ReadFile(mirrorPath(s.root, reference))
	if err != nil {
		return Image{}, false
	}
	var mirror struct {
		Digest string `json:"digest"`
	}
	if json.Unmarshal(data, &mirror) != nil || mirror.Digest == "" {
		return Image{}, false
	}
	cached, ok := s.cached(mirror.Digest)
	if !ok {
		return Image{}, false
	}
	cached.Reference = reference
	return cached, true
}

func (s *Store) writeMirror(reference string, image Image) error {
	data, err := json.Marshal(struct {
		Reference string `json:"reference"`
		Digest    string `json:"digest"`
	}{Reference: reference, Digest: image.Digest})
	if err != nil {
		return err
	}
	path := mirrorPath(s.root, reference)
	temp := path + ".tmp"
	if err = os.WriteFile(temp, data, 0o644); err != nil {
		return err
	}
	return os.Rename(temp, path)
}

// RootFS returns a cached rootfs without touching the network.
func (s *Store) RootFS(digestString string) (string, bool) {
	if cached, ok := s.cached(digestString); ok {
		return cached.RootFS, true
	}
	return "", false
}

func imageDir(root, digestString string) string {
	safe := strings.NewReplacer(":", "-", "/", "_").Replace(digestString)
	return filepath.Join(root, imagesDir, safe)
}

func mirrorPath(root, reference string) string {
	sum := sha256.Sum256([]byte(reference))
	return filepath.Join(root, mirrorDir, hex.EncodeToString(sum[:])+".json")
}

func copyTree(source, target string) error {
	return filepath.Walk(source, func(path string, info os.FileInfo, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		relative, err := filepath.Rel(source, path)
		if err != nil {
			return err
		}
		if relative == "." {
			return os.MkdirAll(target, 0o755)
		}
		destination := filepath.Join(target, relative)
		switch {
		case info.IsDir():
			return os.MkdirAll(destination, info.Mode().Perm()|0o700)
		case info.Mode()&os.ModeSymlink != 0:
			link, err := os.Readlink(path)
			if err != nil {
				return err
			}
			return os.Symlink(link, destination)
		case info.Mode().IsRegular():
			return copyFile(path, destination, info.Mode().Perm())
		default:
			return nil
		}
	})
}

func copyFile(source, target string, mode os.FileMode) error {
	input, err := os.Open(source)
	if err != nil {
		return err
	}
	defer input.Close()
	output, err := os.OpenFile(target, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, mode)
	if err != nil {
		return err
	}
	if _, err = io.Copy(output, input); err != nil {
		output.Close()
		return err
	}
	return output.Close()
}

func chownTree(root string, uid, gid int) error {
	return filepath.Walk(root, func(path string, info os.FileInfo, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		return os.Lchown(path, uid, gid)
	})
}
