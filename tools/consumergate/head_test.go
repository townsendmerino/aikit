package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/aikit/tools/gate"
)

func TestInDeeperModule(t *testing.T) {
	dirs := map[string]string{rootPath + "/gpu": "gpu", rootPath + "/gpu/anncuda": "gpu/anncuda", rootPath + "/chunk/treesitter": "chunk/treesitter"}
	for _, tc := range []struct {
		file, dir string
		want      bool
	}{
		{"gpu/metal.go", "gpu", false},
		{"gpu/anncuda/backend.go", "gpu", true},          // another module's file
		{"gpu/anncuda/backend.go", "gpu/anncuda", false}, // its own
		{"gpu/anncudax/x.go", "gpu", false},              // a prefix of a name is not a parent
		{"chunk/treesitter/x.go", "chunk/treesitter", false},
	} {
		if got := inDeeperModule(tc.file, tc.dir, dirs); got != tc.want {
			t.Errorf("inDeeperModule(%q, %q) = %v, want %v", tc.file, tc.dir, got, tc.want)
		}
	}
}

func TestInRepo(t *testing.T) {
	var mf modFile
	mf.Require = []struct{ Path, Version string }{
		{rootPath, "v1.75.0"}, {rootPath + "/gpu", "v0.35.0"}, {"github.com/ebitengine/purego", "v0.9.0"},
		{"github.com/townsendmerino/aikitx", "v1.0.0"}, // not this repo
	}
	paths, label := inRepo(mf)
	if len(paths) != 2 || label != "root@v1.75.0,gpu@v0.35.0" {
		t.Errorf("inRepo = %v, %q; want the two in-repo requires, labelled root@v1.75.0,gpu@v0.35.0", paths, label)
	}
}

func TestHeadTestable(t *testing.T) {
	for dir, want := range map[string]bool{".": true, "chunk/treesitter": true, "gpu": false, "gpu/annmetal": false, "gpux": true} {
		if got := headTestable(dir); got != want {
			t.Errorf("headTestable(%q) = %v, want %v", dir, got, want)
		}
	}
}

// A retired module is n/a without touching the network: there is no future tag to protect.
func TestCheckHead_retiredIsNA(t *testing.T) {
	root := t.TempDir()
	dir := filepath.Join(root, "gpu", "old")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	mod := rootPath + "/gpu/old"
	if err := os.WriteFile(filepath.Join(dir, "go.mod"), []byte("// Deprecated: retired.\nmodule "+mod+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	c := checkHead(config{proxy: "off"}, root, mod, map[string]string{mod: "gpu/old"})
	if c.Outcome != gate.NA || c.Field("retired") != "n/a" {
		t.Errorf("retired module: %+v, want n/a", c)
	}
}

// Every published module has a directory, or --head would skip it without saying so.
func TestModuleDirs_coverPublished(t *testing.T) {
	root, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	dirs, err := moduleDirs(root)
	if err != nil {
		t.Fatal(err)
	}
	for m := range published {
		if _, ok := dirs[m]; !ok {
			t.Errorf("published module %s has no go.mod in the tree", m)
		}
	}
}

// --head checks every published module. The root is one of them, and its macOS run is the only CI job that runs the root
// suite on darwin, so leaving it out would lose that without a check going red.
func TestHeadChecks_coverEveryPublishedModule(t *testing.T) {
	rootMod, err := modulePath(filepath.Join("..", "..", "go.mod"))
	if err != nil {
		t.Fatal(err)
	}
	if !published[rootMod] {
		t.Errorf("the root module %s is not in the published list", rootMod)
	}
	var pub []string
	for m := range published {
		pub = append(pub, m)
	}
	names := map[string]bool{}
	for _, c := range headChecks(config{}, "", pub, nil) {
		names[c.Name] = true
	}
	for _, m := range pub {
		if !names[shortLabel(m)] {
			t.Errorf("--head does not check %s", m)
		}
	}
}

// writeModule writes files (path → contents) as a module with no requires and returns its directory.
func writeModule(t *testing.T, files map[string]string) string {
	t.Helper()
	dir := t.TempDir()
	files["go.mod"] = "module sample.invalid/m\n\ngo 1.27.0\n"
	for name, body := range files {
		p := filepath.Join(dir, filepath.FromSlash(name))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

// A failing test is named, even though `go test ./...` prints the passing packages before it, and its output reaches
// the log. Its message holds "512 ", which the unreachable-proxy pattern takes for a 5xx status: a test that ran and
// failed is a FAIL all the same.
func TestVetAndTest_namesTheFailingTest(t *testing.T) {
	dir := writeModule(t, map[string]string{
		"apass/a_test.go": "package apass\n\nimport \"testing\"\n\nfunc TestFine(t *testing.T) {}\n",
		"bfail/b_test.go": "package bfail\n\nimport \"testing\"\n\nfunc TestBroken(t *testing.T) { t.Error(\"want 512 tokens\") }\n",
	})
	var log bytes.Buffer
	fields, outcome := vetAndTest(config{proxy: "off", goos: "any", log: &log}, dir, "", true)
	last := fields[len(fields)-1]
	if want := "TestBroken in sample.invalid/m/bfail"; last.Key != "test" || last.Detail != want {
		t.Errorf("test field = %s, want its detail to be %q", last, want)
	}
	if outcome != gate.Fail {
		t.Errorf("outcome = %s, want FAIL: the test ran and failed", outcome)
	}
	for _, want := range []string{"--- FAIL: TestBroken", "want 512 tokens", "FAIL\tsample.invalid/m/bfail"} {
		if !strings.Contains(log.String(), want) {
			t.Errorf("the log does not contain %q:\n%s", want, log.String())
		}
	}
	if strings.Contains(log.String(), "sample.invalid/m/apass") {
		t.Errorf("the log repeats a passing package:\n%s", log.String())
	}
}

// A leg whose tests pass writes nothing to the log.
func TestVetAndTest_passIsQuiet(t *testing.T) {
	dir := writeModule(t, map[string]string{
		"apass/a_test.go": "package apass\n\nimport \"testing\"\n\nfunc TestFine(t *testing.T) {}\n",
	})
	var log bytes.Buffer
	fields, outcome := vetAndTest(config{proxy: "off", goos: "any", log: &log}, dir, "", true)
	if outcome != gate.OK || fields[len(fields)-1].State != "ok" || log.Len() != 0 {
		t.Errorf("a passing leg: %v, %s, log %q; want ok and an empty log", fields, outcome, log.String())
	}
}
