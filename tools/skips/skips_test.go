package skips

import (
	"bytes"
	"strings"
	"testing"
)

func TestCategory_reasonsFromCensus(t *testing.T) {
	cases := []struct {
		reason, cat string
	}{
		{"no bge-small model at testdata/ — fetch + run scripts/oracle/pin_bge.py", "missing asset"},
		{"testdata/model/ not present; see testdata/README.md", "missing asset"},
		{"no Metal device: Metal is not available", "no GPU device"},
		{"no CUDA backend registered (no GPU?)", "no GPU device"},
		{"EnableResident: no Metal device? ", "no GPU device"},
		{"periodic GPU pass — set AIKIT_GPU_BENCH=1 to run", "env opt-in"},
		{"GOINFER_NOCOPY_PROBE=1 not set", "env opt-in"},
		{"CPU lacks AVX2/FMA; dotFMA asm path not exercised", "cpu feature"},
		{"CPU has no DotProd (ASIMDDP); SDOT kernel not exercisable", "cpu feature"},
		{"speedup measurement runs ~50s; skipped under -short", "short mode"},
		{"NVRTC not found", "missing external tool"},
		{"python3 not found", "missing external tool"},
		{"the two kernels happen to agree bitwise on this input", "other"},
		{"fixture has no fullatt blocks — the windowed/full switch is untested", "other"},
	}
	for _, c := range cases {
		if got := category(c.reason); got != c.cat {
			t.Errorf("category(%q) = %q, want %q", c.reason, got, c.cat)
		}
	}
}

// a canned `go test -json` stream: one pass, two skips (different reasons), one fail.
const jsonStream = `{"Action":"run","Package":"p","Test":"TestPass"}
{"Action":"output","Package":"p","Test":"TestPass","Output":"=== RUN   TestPass\n"}
{"Action":"pass","Package":"p","Test":"TestPass","Elapsed":0}
{"Action":"run","Package":"p","Test":"TestSkipAsset"}
{"Action":"output","Package":"p","Test":"TestSkipAsset","Output":"=== RUN   TestSkipAsset\n"}
{"Action":"output","Package":"p","Test":"TestSkipAsset","Output":"    bge_test.go:19: no bge-small model at testdata/\n"}
{"Action":"output","Package":"p","Test":"TestSkipAsset","Output":"--- SKIP: TestSkipAsset (0.00s)\n"}
{"Action":"skip","Package":"p","Test":"TestSkipAsset","Elapsed":0}
{"Action":"run","Package":"p","Test":"TestSkipGPU"}
{"Action":"output","Package":"p","Test":"TestSkipGPU","Output":"    smoke_test.go:23: no Metal device: unavailable\n"}
{"Action":"skip","Package":"p","Test":"TestSkipGPU","Elapsed":0}
{"Action":"run","Package":"p","Test":"TestFail"}
{"Action":"output","Package":"p","Test":"TestFail","Output":"    x_test.go:5: boom\n"}
{"Action":"fail","Package":"p","Test":"TestFail","Elapsed":0}
{"Action":"fail","Package":"p","Elapsed":0}
`

func TestParse_tallyAndReemit(t *testing.T) {
	// drive Run's stream reader with a canned stream: Run itself execs `go`.
	res := Result{ByReason: map[string]int{}, Examples: map[string]string{}}
	var out bytes.Buffer
	if err := readEvents(&res, strings.NewReader(jsonStream), &out); err != nil {
		t.Fatalf("readEvents: %v", err)
	}
	if res.Passed != 1 || res.Skipped != 2 || res.Failed != 1 {
		t.Fatalf("tally = %d passed, %d skipped, %d failed; want 1/2/1", res.Passed, res.Skipped, res.Failed)
	}
	if res.ByReason["missing asset"] != 1 || res.ByReason["no GPU device"] != 1 {
		t.Errorf("by-reason = %v; want one missing-asset + one no-GPU-device", res.ByReason)
	}
	// the reconstructed log must contain the original RUN line verbatim.
	if !strings.Contains(out.String(), "=== RUN   TestPass") {
		t.Errorf("re-emitted log lost the RUN line:\n%s", out.String())
	}
	sum := res.Summary()
	if !strings.Contains(sum, "1 passed, 2 skipped, 1 FAILED") {
		t.Errorf("summary head = %q", sum)
	}
}

// One event line longer than any fixed line buffer: the reader must take it whole and keep
// tallying the events after it, rather than stopping early.
func TestReadEvents_longLine(t *testing.T) {
	long := `{"Action":"output","Package":"p","Test":"TestLong","Output":"` + strings.Repeat("x", 9<<20) + `\n"}`
	stream := long + "\n" + `{"Action":"pass","Package":"p","Test":"TestLong"}` + "\n" +
		`{"Action":"output","Package":"p","Test":"TestAfter","Output":"--- FAIL: TestAfter (0.00s)\n"}` + "\n" +
		`{"Action":"fail","Package":"p","Test":"TestAfter"}` + "\n"
	res := Result{ByReason: map[string]int{}, Examples: map[string]string{}}
	var out bytes.Buffer
	if err := readEvents(&res, strings.NewReader(stream), &out); err != nil {
		t.Fatalf("readEvents: %v", err)
	}
	if res.Passed != 1 || res.Failed != 1 {
		t.Errorf("tally = %d passed, %d failed; want 1/1", res.Passed, res.Failed)
	}
	if !strings.Contains(out.String(), "--- FAIL: TestAfter") {
		t.Errorf("output after the long line is missing from the re-emitted log")
	}
}
