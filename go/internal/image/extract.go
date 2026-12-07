package image

import (
	"archive/tar"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"sort"
	"strings"
)

type directoryMode struct {
	path string
	mode os.FileMode
}

// ExtractTar unpacks a flattened image tar into dest.
//
// Entries are confined to dest: absolute names, parent escapes, and paths that
// traverse a symlink are rejected instead of followed. Setuid and setgid bits
// are dropped; sticky bits are preserved. Device nodes and FIFOs are skipped
// because the runtime provides /dev; images should not populate it.
func ExtractTar(ctx context.Context, source io.Reader, dest string, chown *Chown) error {
	destination, err := filepath.Abs(dest)
	if err != nil {
		return err
	}
	info, err := os.Stat(destination)
	if err != nil {
		return err
	}
	if !info.IsDir() {
		return fmt.Errorf("%s is not a directory", destination)
	}

	reader := tar.NewReader(source)
	var directories []directoryMode
	for {
		if err = ctx.Err(); err != nil {
			return err
		}
		header, err := reader.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return err
		}
		name, err := safeName(header.Name, false)
		if err != nil {
			return err
		}
		if name == "" || isWhiteout(name) {
			continue
		}
		target := filepath.Join(destination, filepath.FromSlash(name))
		if !within(destination, target) {
			return fmt.Errorf("entry %q escapes the image root", header.Name)
		}

		switch header.Typeflag {
		case tar.TypeDir:
			if err = ensureDirectory(destination, name); err != nil {
				return err
			}
			directories = append(directories, directoryMode{target, sanitizedMode(header.Mode)})
			if err = applyChown(chown, target); err != nil {
				return err
			}

		case tar.TypeReg, tar.TypeRegA:
			if err = ensureDirectory(destination, path.Dir(name)); err != nil {
				return err
			}
			if err = removeNonDirectory(target); err != nil {
				return err
			}
			if err = writeFile(reader, target, header.Mode); err != nil {
				return fmt.Errorf("write %s: %w", name, err)
			}
			if err = applyChown(chown, target); err != nil {
				return err
			}

		case tar.TypeSymlink:
			if err = ensureDirectory(destination, path.Dir(name)); err != nil {
				return err
			}
			if err = removeNonDirectory(target); err != nil {
				return err
			}
			if err = os.Symlink(header.Linkname, target); err != nil {
				return fmt.Errorf("symlink %s: %w", name, err)
			}
			if err = applyChown(chown, target); err != nil {
				return err
			}

		case tar.TypeLink:
			linkName, err := safeName(header.Linkname, true)
			if err != nil {
				return fmt.Errorf("hardlink %s: %w", name, err)
			}
			if err = ensureDirectory(destination, path.Dir(name)); err != nil {
				return err
			}
			if err = removeNonDirectory(target); err != nil {
				return err
			}
			linkTarget := filepath.Join(destination, filepath.FromSlash(linkName))
			if !within(destination, linkTarget) {
				return fmt.Errorf("hardlink %q escapes the image root", header.Linkname)
			}
			if err = os.Link(linkTarget, target); err != nil {
				return fmt.Errorf("hardlink %s -> %s: %w", name, header.Linkname, err)
			}
			if err = applyChown(chown, target); err != nil {
				return err
			}

		case tar.TypeChar, tar.TypeBlock, tar.TypeFifo:
			// /dev is supplied by the runtime; skip image device nodes.

		default:
			// PAX headers and other metadata entries need no filesystem object.
		}
	}

	// Apply restrictive directory modes after all children exist.
	sort.Slice(directories, func(i, j int) bool {
		return len(directories[i].path) > len(directories[j].path)
	})
	for _, directory := range directories {
		if err = os.Chmod(directory.path, directory.mode); err != nil {
			return err
		}
	}
	return nil
}

func writeFile(source io.Reader, target string, mode int64) error {
	file, err := os.OpenFile(target, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, sanitizedMode(mode))
	if err != nil {
		return err
	}
	if _, err = io.Copy(file, source); err != nil {
		file.Close()
		return err
	}
	if err = file.Close(); err != nil {
		return err
	}
	return os.Chmod(target, sanitizedMode(mode))
}

func sanitizedMode(mode int64) os.FileMode {
	result := os.FileMode(mode) & os.ModePerm
	if mode&0o1000 != 0 {
		result |= os.ModeSticky
	}
	return result
}

func safeName(name string, allowAbsolute bool) (string, error) {
	if name == "" {
		return "", errors.New("empty tar entry name")
	}
	if strings.ContainsRune(name, '\\') {
		return "", fmt.Errorf("tar entry %q uses a backslash", name)
	}
	if len(name) >= 2 && name[1] == ':' {
		return "", fmt.Errorf("tar entry %q has a drive letter", name)
	}
	trimmed := name
	if allowAbsolute {
		trimmed = strings.TrimPrefix(trimmed, "/")
	} else if strings.HasPrefix(trimmed, "/") {
		return "", fmt.Errorf("tar entry %q is absolute", name)
	}
	cleaned := path.Clean(trimmed)
	if cleaned == "." || cleaned == "" {
		return "", nil
	}
	if cleaned == ".." || strings.HasPrefix(cleaned, "../") {
		return "", fmt.Errorf("tar entry %q escapes the image root", name)
	}
	return cleaned, nil
}

func isWhiteout(name string) bool {
	return strings.HasPrefix(path.Base(name), ".wh.")
}

func within(root, target string) bool {
	relative, err := filepath.Rel(root, target)
	if err != nil {
		return false
	}
	return relative != ".." && !strings.HasPrefix(relative, ".."+string(os.PathSeparator))
}

// ensureDirectory creates each path component and refuses to follow symlinks.
func ensureDirectory(root, relative string) error {
	if relative == "" || relative == "." {
		return nil
	}
	current := root
	for _, part := range strings.Split(relative, "/") {
		if part == "" || part == "." {
			continue
		}
		current = filepath.Join(current, part)
		info, err := os.Lstat(current)
		if errors.Is(err, os.ErrNotExist) {
			if err = os.Mkdir(current, 0o755); err != nil {
				return err
			}
			continue
		}
		if err != nil {
			return err
		}
		if info.Mode()&os.ModeSymlink != 0 {
			return fmt.Errorf("refusing to traverse symlink %s", current)
		}
		if !info.IsDir() {
			return fmt.Errorf("%s is not a directory", current)
		}
	}
	return nil
}

func removeNonDirectory(target string) error {
	info, err := os.Lstat(target)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	if info.IsDir() {
		return fmt.Errorf("refusing to replace directory %s", target)
	}
	return os.Remove(target)
}

func applyChown(chown *Chown, target string) error {
	if chown == nil {
		return nil
	}
	return os.Lchown(target, chown.UID, chown.GID)
}
