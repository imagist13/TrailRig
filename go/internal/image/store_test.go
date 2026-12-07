package image

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestImportAndLocalPull(t *testing.T) {
	base := t.TempDir()
	source := filepath.Join(base, "source")
	if err := os.MkdirAll(filepath.Join(source, "bin"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(source, "bin", "harness"), []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	state := filepath.Join(base, "state")
	store, err := New(state, Options{})
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	imported, err := store.Import(context.Background(), "trailrig/counter:dev", source)
	if err != nil {
		t.Fatalf("Import: %v", err)
	}
	if !strings.HasPrefix(imported.Digest, "local-") {
		t.Fatalf("digest = %q", imported.Digest)
	}
	data, err := os.ReadFile(filepath.Join(imported.RootFS, "bin", "harness"))
	if err != nil || string(data) != "#!/bin/sh\n" {
		t.Fatalf("harness = %q, %v", data, err)
	}

	again, err := store.Import(context.Background(), "trailrig/counter:dev", source)
	if err != nil {
		t.Fatalf("second Import: %v", err)
	}
	if again.Digest != imported.Digest || again.RootFS != imported.RootFS {
		t.Fatalf("second import = %+v, first = %+v", again, imported)
	}

	// Pull short-circuits on the local reference, so no registry is contacted.
	pulled, err := store.Pull(context.Background(), "trailrig/counter:dev")
	if err != nil {
		t.Fatalf("local Pull: %v", err)
	}
	if pulled.Digest != imported.Digest {
		t.Fatalf("pulled = %+v, imported = %+v", pulled, imported)
	}

	if _, ok := store.RootFS(imported.Digest); !ok {
		t.Fatal("RootFS did not find the imported image")
	}
	if err = os.WriteFile(filepath.Join(imported.RootFS, "extra"), []byte("x"), 0o644); err != nil {
		t.Fatalf("rootfs is not writable by the owner: %v", err)
	}
}

func TestImportValidation(t *testing.T) {
	store, err := New(t.TempDir(), Options{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err = store.Import(context.Background(), "", t.TempDir()); err == nil {
		t.Fatal("empty reference accepted")
	}
	file := filepath.Join(t.TempDir(), "file")
	if err := os.WriteFile(file, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err = store.Import(context.Background(), "trailrig/counter:dev", file); err == nil {
		t.Fatal("file rootfs accepted")
	}
	if _, err = store.Import(context.Background(), "trailrig/counter:dev", filepath.Join(t.TempDir(), "missing")); err == nil {
		t.Fatal("missing rootfs accepted")
	}
}

func TestImageDirSanitizesDigest(t *testing.T) {
	dir := imageDir(filepath.Join("state"), "sha256:abc/def:ghi")
	relative, err := filepath.Rel(filepath.Join("state", "images"), dir)
	if err != nil {
		t.Fatal(err)
	}
	if strings.ContainsAny(relative, `/\`) {
		t.Fatalf("digest produced nested path %q", relative)
	}
}
