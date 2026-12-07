package safetensors

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func TestErrFormat(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "short.st")
	if err := os.WriteFile(p, []byte("xx"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := OpenSafetensors(p); !errors.Is(err, ErrFormat) {
		t.Errorf("safetensors truncated: want ErrFormat, got %v", err)
	}
}
