package image

import (
	"archive/tar"
	"bytes"
	"context"
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

type entry struct {
	name    string
	kind    byte
	mode    int64
	content string
	link    string
}

func tarStream(t *testing.T, entries ...entry) *bytes.Reader {
	t.Helper()
	var buffer bytes.Buffer
	writer := tar.NewWriter(&buffer)
	for _, item := range entries {
		header := &tar.Header{
			Name:     item.name,
			Typeflag: item.kind,
			Mode:     item.mode,
		}
		if item.kind == tar.TypeReg || item.kind == tar.TypeRegA {
			header.Size = int64(len(item.content))
		}
		if item.kind == tar.TypeSymlink || item.kind == tar.TypeLink {
			header.Linkname = item.link
		}
		if err := writer.WriteHeader(header); err != nil {
			t.Fatalf("write header %s: %v", item.name, err)
		}
		if header.Size > 0 {
			if _, err := writer.Write([]byte(item.content)); err != nil {
				t.Fatalf("write body %s: %v", item.name, err)
			}
		}
	}
	if err := writer.Close(); err != nil {
		t.Fatalf("close tar: %v", err)
	}
	return bytes.NewReader(buffer.Bytes())
}

func extract(t *testing.T, stream *bytes.Reader) (string, error) {
	t.Helper()
	destination := filepath.Join(t.TempDir(), "rootfs")
	if err := os.Mkdir(destination, 0o755); err != nil {
		t.Fatalf("mkdir rootfs: %v", err)
	}
	err := ExtractTar(context.Background(), stream, destination, nil)
	return destination, err
}

func TestExtractTarFilesAndDirectories(t *testing.T) {
	stream := tarStream(t,
		entry{name: "etc", kind: tar.TypeDir, mode: 0o755},
		entry{name: "etc/hello.txt", kind: tar.TypeReg, mode: 0o640, content: "hello"},
		entry{name: "usr/bin", kind: tar.TypeDir, mode: 0o755},
		entry{name: "usr/bin/tool", kind: tar.TypeReg, mode: 0o755, content: "#!/bin/sh\n"},
		entry{name: "readonly", kind: tar.TypeDir, mode: 0o555},
		entry{name: "readonly/data", kind: tar.TypeReg, mode: 0o444, content: "locked"},
	)
	root, err := extract(t, stream)
	if err != nil {
		t.Fatalf("ExtractTar: %v", err)
	}
	if data, err := os.ReadFile(filepath.Join(root, "etc", "hello.txt")); err != nil || string(data) != "hello" {
		t.Fatalf("hello = %q, %v", data, err)
	}
	if data, err := os.ReadFile(filepath.Join(root, "readonly", "data")); err != nil || string(data) != "locked" {
		t.Fatalf("readonly/data = %q, %v", data, err)
	}
	if runtime.GOOS != "windows" {
		info, err := os.Stat(filepath.Join(root, "etc", "hello.txt"))
		if err != nil {
			t.Fatal(err)
		}
		if info.Mode().Perm() != 0o640 {
			t.Fatalf("hello mode = %o, want 640", info.Mode().Perm())
		}
		info, err = os.Stat(filepath.Join(root, "readonly"))
		if err != nil {
			t.Fatal(err)
		}
		if info.Mode().Perm() != 0o555 {
			t.Fatalf("readonly mode = %o, want 555", info.Mode().Perm())
		}
	}
}

func TestExtractTarSkipsWhiteoutsAndDevices(t *testing.T) {
	stream := tarStream(t,
		entry{name: "etc", kind: tar.TypeDir, mode: 0o755},
		entry{name: "etc/gone", kind: tar.TypeReg, mode: 0o644, content: "x"},
		entry{name: "etc/.wh.gone", kind: tar.TypeReg, mode: 0o644},
		entry{name: "dev/null", kind: tar.TypeChar, mode: 0o666},
	)
	root, err := extract(t, stream)
	if err != nil {
		t.Fatalf("ExtractTar: %v", err)
	}
	if _, err = os.Stat(filepath.Join(root, "etc", ".wh.gone")); !os.IsNotExist(err) {
		t.Fatalf("whiteout was materialized: %v", err)
	}
	if _, err = os.Stat(filepath.Join(root, "dev")); !os.IsNotExist(err) {
		t.Fatalf("device node created a path: %v", err)
	}
}

func TestExtractTarSymlinkAndHardlink(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("creating symlinks on Windows needs developer mode")
	}
	stream := tarStream(t,
		entry{name: "usr", kind: tar.TypeDir, mode: 0o755},
		entry{name: "usr/bin", kind: tar.TypeDir, mode: 0o755},
		entry{name: "usr/bin/tool", kind: tar.TypeReg, mode: 0o755, content: "tool"},
		entry{name: "bin", kind: tar.TypeDir, mode: 0o755},
		entry{name: "bin/tool", kind: tar.TypeSymlink, mode: 0o777, link: "../usr/bin/tool"},
		entry{name: "bin/tool-hard", kind: tar.TypeLink, mode: 0o755, link: "usr/bin/tool"},
	)
	root, err := extract(t, stream)
	if err != nil {
		t.Fatalf("ExtractTar: %v", err)
	}
	link, err := os.Readlink(filepath.Join(root, "bin", "tool"))
	if err != nil || link != "../usr/bin/tool" {
		t.Fatalf("symlink = %q, %v", link, err)
	}
	data, err := os.ReadFile(filepath.Join(root, "bin", "tool-hard"))
	if err != nil || string(data) != "tool" {
		t.Fatalf("hardlink content = %q, %v", data, err)
	}
}

func TestExtractTarRejectsUnsafeNames(t *testing.T) {
	for _, name := range []string{
		"../evil",
		"/etc/passwd",
		"foo/../../evil",
		"C:/evil",
		`foo\bar`,
	} {
		t.Run(name, func(t *testing.T) {
			stream := tarStream(t,
				entry{name: name, kind: tar.TypeReg, mode: 0o644, content: "bad"},
			)
			if _, err := extract(t, stream); err == nil {
				t.Fatalf("entry %q was accepted", name)
			}
		})
	}
}

func TestExtractTarRejectsSymlinkTraversal(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("creating symlinks on Windows needs developer mode")
	}
	outside := filepath.Join(t.TempDir(), "outside")
	if err := os.Mkdir(outside, 0o755); err != nil {
		t.Fatal(err)
	}
	stream := tarStream(t,
		entry{name: "escape", kind: tar.TypeSymlink, mode: 0o777, link: outside},
		entry{name: "escape/owned", kind: tar.TypeReg, mode: 0o644, content: "bad"},
	)
	if _, err := extract(t, stream); err == nil {
		t.Fatal("symlink parent traversal was accepted")
	}
	if _, err := os.Stat(filepath.Join(outside, "owned")); !os.IsNotExist(err) {
		t.Fatalf("wrote outside the image root: %v", err)
	}
}

func TestExtractTarReplacesExistingSymlink(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("creating symlinks on Windows needs developer mode")
	}
	outside := filepath.Join(t.TempDir(), "outside.txt")
	if err := os.WriteFile(outside, []byte("safe"), 0o644); err != nil {
		t.Fatal(err)
	}
	destination := filepath.Join(t.TempDir(), "rootfs")
	if err := os.Mkdir(destination, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(destination, "target")); err != nil {
		t.Fatal(err)
	}

	stream := tarStream(t,
		entry{name: "target", kind: tar.TypeReg, mode: 0o644, content: "from-image"},
	)
	if err := ExtractTar(context.Background(), stream, destination, nil); err != nil {
		t.Fatalf("ExtractTar: %v", err)
	}
	if data, err := os.ReadFile(outside); err != nil || string(data) != "safe" {
		t.Fatalf("outside file was modified: %q, %v", data, err)
	}
	if data, err := os.ReadFile(filepath.Join(destination, "target")); err != nil || string(data) != "from-image" {
		t.Fatalf("target = %q, %v", data, err)
	}
}

func TestExtractTarDropsSetuid(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("setuid bits are not modeled on Windows")
	}
	stream := tarStream(t,
		entry{name: "suid", kind: tar.TypeReg, mode: 0o4755, content: "x"},
	)
	root, err := extract(t, stream)
	if err != nil {
		t.Fatalf("ExtractTar: %v", err)
	}
	info, err := os.Stat(filepath.Join(root, "suid"))
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode()&os.ModeSetuid != 0 {
		t.Fatalf("setuid survived extraction: %v", info.Mode())
	}
	if info.Mode().Perm() != 0o755 {
		t.Fatalf("mode = %o, want 755", info.Mode().Perm())
	}
}

func TestSafeName(t *testing.T) {
	cases := map[string]string{
		"./etc/hosts": "etc/hosts",
		"a/b/c":       "a/b/c",
		".":           "",
	}
	for input, want := range cases {
		got, err := safeName(input, false)
		if err != nil || got != want {
			t.Fatalf("safeName(%q) = %q, %v; want %q", input, got, err, want)
		}
	}
	for _, input := range []string{"", "..", "../x", "a/../../b", `a\b`} {
		if got, err := safeName(input, false); err == nil {
			t.Fatalf("safeName(%q) = %q, want error", input, got)
		}
	}
	if got, err := safeName("/usr/bin/tool", true); err != nil || got != "usr/bin/tool" {
		t.Fatalf("absolute hardlink target = %q, %v", got, err)
	}
}
