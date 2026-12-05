package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/aikit/tools/gate"
)

// A quarantined module imported only from a file that imports "C" is in CI's dependency graph
// (cgo on) but not in a cgo-off one; the check must see it.
func TestCheckNoCgoDeps_seesCgoOnlyImports(t *testing.T) {
	dir := t.TempDir()
	files := map[string]string{
		"dep/go.mod":    "module example.com/webgpu\ngo 1.24\n",
		"dep/webgpu.go": "package webgpu\n",
		"m/go.mod":      "module example.com/m\ngo 1.24\nrequire example.com/webgpu v0.0.0\nreplace example.com/webgpu => ../dep\n",
		"m/a.go":        "package a\n",
		"m/a_cgo.go":    "package a\nimport \"C\"\nimport _ \"example.com/webgpu\"\n",
	}
	for name, body := range files {
		p := filepath.Join(dir, name)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if c := checkNoCgoDeps(filepath.Join(dir, "m")); c.Outcome != gate.Fail {
		t.Errorf("a webgpu import reachable only with cgo on: checkNoCgoDeps = %q, want %q", c.Outcome, gate.Fail)
	}
}
