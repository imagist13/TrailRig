package runtime

import (
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"os"
	"path"
	"path/filepath"
	"strings"
	"sync"
)

const defaultPath = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

func containerPath(target string) (string, error) {
	if !strings.HasPrefix(target, "/") {
		return "", fmt.Errorf("container path %q must be absolute", target)
	}
	cleaned := path.Clean(target)
	if cleaned == "/" {
		return "", fmt.Errorf("container path %q names the root", target)
	}
	return strings.TrimPrefix(cleaned, "/"), nil
}

func safeToken(value string) string {
	var builder strings.Builder
	for _, char := range value {
		switch {
		case char >= 'a' && char <= 'z',
			char >= 'A' && char <= 'Z',
			char >= '0' && char <= '9',
			char == '-', char == '_', char == '.':
			builder.WriteRune(char)
		default:
			builder.WriteByte('_')
		}
		if builder.Len() >= 48 {
			break
		}
	}
	if builder.Len() == 0 {
		return "session"
	}
	return builder.String()
}

func randomID() (string, error) {
	buffer := make([]byte, 8)
	if _, err := rand.Read(buffer); err != nil {
		return "", err
	}
	return hex.EncodeToString(buffer), nil
}

// lookPathIn resolves a command against a container PATH instead of the host's.
func lookPathIn(command, pathValue string) (string, error) {
	if strings.ContainsRune(command, '/') {
		return command, nil
	}
	if pathValue == "" {
		pathValue = defaultPath
	}
	for _, directory := range filepath.SplitList(pathValue) {
		candidate := filepath.Join(directory, command)
		info, err := os.Stat(candidate)
		if err != nil || info.IsDir() || info.Mode()&0o111 == 0 {
			continue
		}
		return candidate, nil
	}
	return "", fmt.Errorf("executable %q not found in PATH", command)
}

// cappedBuffer keeps the first limit bytes written to it.
type cappedBuffer struct {
	mu        sync.Mutex
	data      []byte
	limit     int
	truncated bool
}

func newCappedBuffer(limit int) *cappedBuffer {
	return &cappedBuffer{limit: limit}
}

func (buffer *cappedBuffer) Write(payload []byte) (int, error) {
	buffer.mu.Lock()
	defer buffer.mu.Unlock()
	remaining := buffer.limit - len(buffer.data)
	if remaining <= 0 {
		buffer.truncated = true
		return len(payload), nil
	}
	if len(payload) > remaining {
		buffer.data = append(buffer.data, payload[:remaining]...)
		buffer.truncated = true
		return len(payload), nil
	}
	buffer.data = append(buffer.data, payload...)
	return len(payload), nil
}

func (buffer *cappedBuffer) String() string {
	buffer.mu.Lock()
	defer buffer.mu.Unlock()
	result := string(buffer.data)
	if buffer.truncated {
		result += "\n[trailrig: output truncated]"
	}
	return result
}
