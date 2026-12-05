package skips

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// writeModule writes a one-package module into a temp dir: a.go plus the given a_test.go.
func writeModule(t *testing.T, testSrc string) string {
	t.Helper()
	dir := t.TempDir()
	files := map[string]string{
		"go.mod":    "module example.com/m\ngo 1.24\n",
		"a.go":      "package a\nfunc A() int { return 1 }\n",
		"a_test.go": testSrc,
	}
	for name, body := range files {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

// preflight's goTest hands Run a *bytes.Buffer and scans it for "--- FAIL" lines; the
// child's stderr is copied into the same writer from another goroutine. Run under -race this
// also checks that the two writers are serialized.
func TestRun_failingTestLinesReachABuffer(t *testing.T) {
	dir := writeModule(t, "package a\nimport \"testing\"\nfunc TestA(t *testing.T) { t.Fatal(\"boom\") }\n")
	var out bytes.Buffer
	res, err := Run(dir, []string{"GOWORK=off", "GOFLAGS=-mod=mod"}, []string{"./..."}, &out)
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if res.Failed != 1 || res.ExitCode == 0 {
		t.Fatalf("Failed = %d, exit = %d; want 1 failed test and a non-zero exit", res.Failed, res.ExitCode)
	}
	if !strings.Contains(out.String(), "--- FAIL: TestA") {
		t.Errorf("the failing test's line is missing from the re-emitted log:\n%s", out.String())
	}
}

// `go test -json` reports compiler errors as build-output events; Run must re-emit them.
func TestRun_buildErrorTextSurvives(t *testing.T) {
	dir := writeModule(t, "package a\nimport \"testing\"\nfunc TestA(t *testing.T) { var x int = \"not an int\"; _ = x }\n")
	var out bytes.Buffer
	res, err := Run(dir, []string{"GOWORK=off", "GOFLAGS=-mod=mod"}, []string{"./..."}, &out)
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if res.ExitCode == 0 {
		t.Fatalf("exit code 0 for a package that does not compile")
	}
	if !strings.Contains(out.String(), "cannot use") {
		t.Errorf("the compiler's error message is missing from the re-emitted log:\n%s", out.String())
	}
}
