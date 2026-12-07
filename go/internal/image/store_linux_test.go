//go:build linux

package image

import (
	"context"
	"os"
	"path/filepath"
	"syscall"
	"testing"
)

func TestImportAppliesChown(t *testing.T) {
	if os.Geteuid() != 0 {
		t.Skip("changing file ownership requires root")
	}
	const uid, gid = 65534, 65534
	source := t.TempDir()
	if err := os.MkdirAll(filepath.Join(source, "bin"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(source, "bin", "harness"), []byte("bin"), 0o755); err != nil {
		t.Fatal(err)
	}
	store, err := New(t.TempDir(), Options{Chown: &Chown{UID: uid, GID: gid}})
	if err != nil {
		t.Fatal(err)
	}
	imported, err := store.Import(context.Background(), "trailrig/chown:dev", source)
	if err != nil {
		t.Fatalf("Import: %v", err)
	}
	for _, path := range []string{
		imported.RootFS,
		filepath.Join(imported.RootFS, "bin"),
		filepath.Join(imported.RootFS, "bin", "harness"),
	} {
		info, err := os.Lstat(path)
		if err != nil {
			t.Fatal(err)
		}
		stat, ok := info.Sys().(*syscall.Stat_t)
		if !ok {
			t.Fatalf("%s has no stat_t", path)
		}
		if int(stat.Uid) != uid || int(stat.Gid) != gid {
			t.Fatalf("%s owned by %d:%d, want %d:%d", path, stat.Uid, stat.Gid, uid, gid)
		}
	}
}
