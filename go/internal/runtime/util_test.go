package runtime

import (
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

func TestContainerPath(t *testing.T) {
	cases := map[string]string{
		"/etc/hosts":             "etc/hosts",
		"/workspace/run.json":    "workspace/run.json",
		"/a/../b":                "b",
		"/root/.config/app.json": "root/.config/app.json",
	}
	for input, want := range cases {
		got, err := containerPath(input)
		if err != nil || got != want {
			t.Fatalf("containerPath(%q) = %q, %v; want %q", input, got, err, want)
		}
	}
	for _, input := range []string{"relative", "/"} {
		if got, err := containerPath(input); err == nil {
			t.Fatalf("containerPath(%q) = %q, want error", input, got)
		}
	}
}

func TestSafeToken(t *testing.T) {
	if got := safeToken("session 1/with:bad chars"); got != "session_1_with_bad_chars" {
		t.Fatalf("safeToken = %q", got)
	}
	if got := safeToken(""); got != "session" {
		t.Fatalf("safeToken empty = %q", got)
	}
	if got := safeToken(string(make([]byte, 100))); len(got) > 48 {
		t.Fatalf("safeToken length = %d", len(got))
	}
}

func TestCappedBuffer(t *testing.T) {
	buffer := newCappedBuffer(4)
	if _, err := buffer.Write([]byte("hello")); err != nil {
		t.Fatal(err)
	}
	if got := buffer.String(); got != "hell\n[trailrig: output truncated]" {
		t.Fatalf("String = %q", got)
	}
}

func TestLookPathIn(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("PATH lookup is asserted with POSIX layout")
	}
	directory := t.TempDir()
	binary := filepath.Join(directory, "tool")
	if err := os.WriteFile(binary, []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	found, err := lookPathIn("tool", directory)
	if err != nil || found != binary {
		t.Fatalf("lookPathIn = %q, %v; want %q", found, err, binary)
	}
	if _, err = lookPathIn("missing", directory); err == nil {
		t.Fatal("missing executable resolved")
	}
	if found, err = lookPathIn("/bin/sh", ""); err != nil || found != "/bin/sh" {
		t.Fatalf("absolute command = %q, %v", found, err)
	}
}

func TestMountAcceptsPlanReadOnlySpelling(t *testing.T) {
	payload := `{
		"command": ["true"],
		"rootfs": "/rootfs",
		"mounts": [
			{"source": "/a", "target": "/a", "read_only": true},
			{"source": "/b", "target": "/b", "readonly": true},
			{"source": "/c", "target": "/tmp"}
		]
	}`
	var spec Spec
	if err := json.Unmarshal([]byte(payload), &spec); err != nil {
		t.Fatalf("decode spec: %v", err)
	}
	want := []bool{true, true, false}
	for index, mount := range spec.Mounts {
		if mount.ReadOnly != want[index] {
			t.Fatalf("mount %d ReadOnly = %v, want %v", index, mount.ReadOnly, want[index])
		}
	}
}

func TestSpecDefaultsAndValidation(t *testing.T) {
	spec := Spec{Image: "python:3.12", Command: []string{"true"}}
	if err := spec.validate(); err != nil {
		t.Fatalf("validate: %v", err)
	}
	spec.applyDefaults()
	if spec.WorkDir != "/workspace" || spec.TimeoutSeconds != 1800 ||
		spec.Limits.MemoryBytes == 0 || spec.Limits.Pids != 256 {
		t.Fatalf("defaults = %+v", spec)
	}

	for _, network := range []string{"host", "none", "bridge"} {
		candidate := Spec{Image: "x", Command: []string{"true"}, Network: network}
		if err := candidate.validate(); err != nil {
			t.Fatalf("network %q rejected: %v", network, err)
		}
	}

	bad := []Spec{
		{},
		{Image: "x", Command: []string{""}},
		{Command: []string{"true"}},
		{Image: "x", Command: []string{"true"}, Network: "overlay"},
		{Image: "x", Command: []string{"true"}, WorkDir: "relative"},
		{Image: "x", Command: []string{"true"}, Workspace: "relative"},
		{Image: "x", Command: []string{"true"}, Mounts: []Mount{{Source: "rel", Target: "/x"}}},
		{Image: "x", Command: []string{"true"}, Mounts: []Mount{{Source: "/x", Target: "rel"}}},
		{Image: "x", Command: []string{"true"}, Files: map[string]string{"rel": "x"}},
	}
	for index, candidate := range bad {
		if err := candidate.validate(); err == nil {
			t.Fatalf("case %d was accepted: %+v", index, candidate)
		}
	}
}
