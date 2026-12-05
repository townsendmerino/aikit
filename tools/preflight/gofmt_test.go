package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/aikit/tools/gate"
)

// gofmt's pass condition is empty output, which is also what a gofmt that never ran prints.
func TestCheckGofmt_missingGofmtIsInconclusive(t *testing.T) {
	root := t.TempDir()
	t.Setenv("PATH", t.TempDir()) // a PATH with no gofmt on it
	if c := checkGofmt(root); c.Outcome != gate.Inconclusive {
		t.Errorf("gofmt could not be executed, and the gofmt check reported %q; want %q", c.Outcome, gate.Inconclusive)
	}
}

func TestCheckGofmt_outcomes(t *testing.T) {
	cases := []struct {
		name, src string
		want      gate.Outcome
	}{
		{"formatted", "package a\n", gate.OK},
		{"unformatted", "package a\nfunc  A() {}\n", gate.Fail},
		{"unparsable", "package a\nfunc A( {\n", gate.Fail},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			root := t.TempDir()
			if err := os.WriteFile(filepath.Join(root, "a.go"), []byte(tc.src), 0o644); err != nil {
				t.Fatal(err)
			}
			if c := checkGofmt(root); c.Outcome != tc.want {
				t.Errorf("checkGofmt = %q, want %q (fields %v)", c.Outcome, tc.want, c.Fields)
			}
		})
	}
}
