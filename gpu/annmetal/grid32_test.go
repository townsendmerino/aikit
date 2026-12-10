//go:build darwin

package annmetal

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/townsendmerino/aikit/v2/ann"
)

// The kernels index rows and the dispatch grid with 32-bit values. These tests pin the two
// places that used to matter: a batch whose thread count does not fit one grid (runGEMM splits
// it), and a row whose byte offset does not fit 32 bits (the kernels compute it in 64).

// withGridLimit lowers maxGridThreads for one test, so the split launch runs at a size a unit
// test can afford.
func withGridLimit(t *testing.T, limit int) {
	old := maxGridThreads
	maxGridThreads = limit
	t.Cleanup(func() { maxGridThreads = old })
}

// TestMetalGEMM_splitLaunchMatchesOneLaunch scores one batch in a single launch and again with
// the grid limit lowered until the same batch needs many, and requires the two score matrices
// to be the same bits and the device top-k to be the same hits. Limits are chosen so a chunk
// is one query block, several, and one that leaves a short last chunk; M is not a multiple of
// the block so the last block is partial too.
func TestMetalGEMM_splitLaunchMatchesOneLaunch(t *testing.T) {
	if registered == nil {
		t.Skip("no Metal device")
	}
	rng := rand.New(rand.NewSource(11))
	const n, dim, M, k = 3000, 96, 61, 7
	vecs := randUnit(rng, n, dim)
	queries := randUnit(rng, M, dim)
	idx := ann.NewFlatI8(vecs)
	if err := idx.EnableGPU(); err != nil {
		t.Fatalf("EnableGPU: %v", err)
	}
	defer idx.Close()

	// k = n takes the full-score path (ScoreBatch); small k takes the device top-k.
	wantAll, wantTop := idx.QueryBatch(queries, n), idx.QueryBatch(queries, k)
	perBlock := n * registered.gemmqW
	for _, blocks := range []int{1, 3, 5} {
		withGridLimit(t, blocks*perBlock+perBlock/2) // room for `blocks` blocks and not one more
		gotAll, gotTop := idx.QueryBatch(queries, n), idx.QueryBatch(queries, k)
		for m := range queries {
			if !slices.Equal(gotAll[m], wantAll[m]) {
				t.Fatalf("%d block(s) per launch: query %d's full ranking differs from the single launch's", blocks, m)
			}
			if !slices.Equal(gotTop[m], wantTop[m]) {
				t.Fatalf("%d block(s) per launch: query %d's top-%d is %+v, the single launch gave %+v", blocks, m, k, gotTop[m], wantTop[m])
			}
		}
	}
	// Vacuity: the batch is not one answer repeated.
	if wantTop[0][0].Index == wantTop[1][0].Index && wantTop[1][0].Index == wantTop[2][0].Index {
		t.Error("the first three queries share a top hit; the comparison above proves little")
	}
}

// TestMetalIndex_refusesRowsPastTheGrid pins that an index too long for even one query block
// to fit the grid is declined when it is built — EnableGPU reports an error and the index keeps
// scoring on the CPU — instead of being accepted and scored with part of the grid missing.
func TestMetalIndex_refusesRowsPastTheGrid(t *testing.T) {
	if registered == nil {
		t.Skip("no Metal device")
	}
	rng := rand.New(rand.NewSource(12))
	const n, dim = 500, 32
	vecs := randUnit(rng, n, dim)
	w := max(registered.gemvW, registered.gemmqW)

	withGridLimit(t, n*w-1)
	idx := ann.NewFlatI8(vecs)
	defer idx.Close()
	if err := idx.EnableGPU(); err == nil {
		t.Fatalf("EnableGPU accepted %d rows with a grid of %d threads (%d needed)", n, maxGridThreads, n*w)
	}
	q := randUnit(rng, 1, dim)[0]
	if got, want := idx.Query(q, 5), ann.NewFlatI8(vecs).Query(q, 5); !slices.Equal(got, want) {
		t.Errorf("after the decline the index answers %+v, the CPU index %+v", got, want)
	}

	maxGridThreads = n * w // exactly enough
	ok := ann.NewFlatI8(vecs)
	defer ok.Close()
	if err := ok.EnableGPU(); err != nil {
		t.Errorf("EnableGPU declined %d rows with a grid of exactly %d threads: %v", n, maxGridThreads, err)
	}
}

// bigEnv gates the two tests below, which need about 4.3 GB of memory each and so do not run
// by default:
//
//	AIKIT_GPU_BIG=1 GOWORK=off go test . -run TestMetalBig -v -timeout 10m
const bigEnv = "AIKIT_GPU_BIG"

// TestMetalBig_rowOffsetPast4GiB scores an index whose codes span more than 4 GiB, so the last
// rows' byte offsets do not fit 32 bits, and requires those rows to be scored from their own
// codes. The corpus is a SPARSE file (4 GiB of holes, two written rows) loaded through the
// public mmap path, so it costs page cache and no heap.
func TestMetalBig_rowOffsetPast4GiB(t *testing.T) {
	if os.Getenv(bigEnv) == "" {
		t.Skipf("set %s=1 (maps a sparse 4.3 GB index)", bigEnv)
	}
	if registered == nil {
		t.Skip("no Metal device")
	}
	const dim = 1024
	const wrap = (1 << 32) / dim // 4_194_304: the first row whose byte offset does not fit in 32 bits
	const n = wrap + 16
	start := time.Now()
	progress := func(what string) {
		fmt.Fprintf(os.Stderr, "rowOffsetPast4GiB: %-28s elapsed %s\n", what, time.Since(start).Round(time.Millisecond))
	}

	p := filepath.Join(t.TempDir(), "big.fi8")
	f, err := os.Create(p)
	if err != nil {
		t.Fatal(err)
	}
	var hdr [16]byte
	binary.LittleEndian.PutUint32(hdr[0:], 0x46493800) // "FI8\0"
	binary.LittleEndian.PutUint32(hdr[4:], 1)
	binary.LittleEndian.PutUint32(hdr[8:], dim)
	binary.LittleEndian.PutUint32(hdr[12:], n)
	if _, err := f.WriteAt(hdr[:], 0); err != nil {
		t.Fatal(err)
	}
	row := func(j int, code int8) {
		b := make([]byte, dim)
		for i := range b {
			b[i] = byte(code)
		}
		if _, err := f.WriteAt(b, 16+int64(j)*dim); err != nil {
			t.Fatal(err)
		}
	}
	// Row 3 is the one strong positive match. Row n-1 is a strong NEGATIVE match. Every other
	// row is all-zero codes (a hole). A byte offset cut to 32 bits would score row wrap+3 from
	// row 3's codes and row n-1 from row 15's (zeros).
	row(3, 100)
	row(n-1, -100)
	scales := make([]byte, n*4)
	for j := range n {
		binary.LittleEndian.PutUint32(scales[j*4:], math.Float32bits(0.01))
	}
	if _, err := f.WriteAt(scales, 16+int64(n)*dim); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	progress("sparse file written")

	cpuIdx, err := ann.LoadFlatI8Mmap(p)
	if err != nil {
		t.Fatal(err)
	}
	defer cpuIdx.Close()
	gpuIdx, err := ann.LoadFlatI8Mmap(p)
	if err != nil {
		t.Fatal(err)
	}
	defer gpuIdx.Close()
	if err := gpuIdx.EnableGPU(); err != nil {
		t.Skipf("EnableGPU declined the 4.3 GB index on this machine: %v", err)
	}
	progress("EnableGPU ok")

	q := make([]float32, dim)
	for i := range q {
		q[i] = 1
	}
	const k = 3
	want := cpuIdx.Query(q, k)
	progress("CPU Query done")
	got := gpuIdx.Query(q, k)
	progress("GPU Query done")
	t.Logf("n=%d dim=%d (n*dim = 2^32 + %d bytes)", n, dim, n*dim-(1<<32))
	t.Logf("CPU top-%d: %+v", k, want)
	t.Logf("GPU top-%d: %+v", k, got)

	// Full ranking, so the negative row is visible too (k >= n takes the Score path).
	all := gpuIdx.Query(q, n)
	progress("GPU full Score done")
	var lastGPU, wrapGPU ann.Hit
	for _, h := range all {
		switch h.Index {
		case n - 1:
			lastGPU = h
		case wrap + 3:
			wrapGPU = h
		}
	}
	t.Logf("GPU score of row %d (codes all -100, CPU score is %.4g): %.4g", n-1, -100.0*127*dim*0.01*(1.0/127), lastGPU.Score)
	t.Logf("GPU score of row %d (codes all 0, CPU score is 0): %.4g", wrap+3, wrapGPU.Score)

	for i := range want {
		if i >= len(got) || got[i].Index != want[i].Index {
			t.Fatalf("GPU ranking diverges from CPU at rank %d: GPU %+v, CPU %+v", i, got, want)
		}
	}
	if wrapGPU.Score != 0 || lastGPU.Score >= 0 {
		t.Fatalf("rows past the 4 GiB byte offset were scored from the wrong codes")
	}
}

// TestMetalBig_batchPast32BitGrid runs a batch whose thread count passes 2^32 at the usual
// SIMD width and requires every query's top-k to match the CPU's — the real-size counterpart
// of TestMetalGEMM_splitLaunchMatchesOneLaunch, with no lowered limit.
func TestMetalBig_batchPast32BitGrid(t *testing.T) {
	if os.Getenv(bigEnv) == "" {
		t.Skipf("set %s=1 (allocates a 4.3 GB device score matrix)", bigEnv)
	}
	if registered == nil {
		t.Skip("no Metal device")
	}
	const N, K = 100_000, 4
	// The largest batch whose launch fits one grid at a SIMD width of 32 (ceil(M/8)*N*32 =
	// 4.2944e9 < 2^32), then the first that does not (4.3008e9): the second runs as two launches.
	t.Run("M=10736_one_launch", func(t *testing.T) { bigBatchParity(t, N, K, 10_736) })
	t.Run("M=10752_two_launches", func(t *testing.T) { bigBatchParity(t, N, K, 10_752) })
}

func bigBatchParity(t *testing.T, N, K, M int) {
	start := time.Now()
	progress := func(what string) {
		fmt.Fprintf(os.Stderr, "batchPast32BitGrid: %-24s elapsed %s\n", what, time.Since(start).Round(time.Millisecond))
	}
	rng := rand.New(rand.NewSource(5))
	vecs := randUnit(rng, N, K)
	queries := randUnit(rng, M, K)
	cpu := ann.NewFlatI8(vecs)
	gpu := ann.NewFlatI8(vecs)
	if err := gpu.EnableGPU(); err != nil {
		t.Skipf("EnableGPU: %v", err)
	}
	defer gpu.Close()

	// Metal keeps only the low 32 bits of a wider grid and still reports the command buffer
	// Completed, so a launch that did not fit would leave the scores past that point zero.
	const k = 5
	want := cpu.QueryBatch(queries, k)
	progress("CPU QueryBatch done")
	got := gpu.QueryBatch(queries, k)
	progress("GPU QueryBatch done")

	bad, firstBad := 0, -1
	for m := range want {
		ok := len(got[m]) == len(want[m])
		for i := 0; ok && i < len(want[m]); i++ {
			ok = got[m][i].Index == want[m][i].Index
		}
		if !ok {
			if firstBad < 0 {
				firstBad = m
			}
			bad++
		}
	}
	if bad != 0 {
		t.Logf("first diverging query %d: GPU %+v", firstBad, got[firstBad])
		t.Logf("                          CPU %+v", want[firstBad])
		t.Logf("last query %d:             GPU %+v", M-1, got[M-1])
		t.Logf("                          CPU %+v", want[M-1])
		t.Fatalf("%d of %d queries (first %d) have a GPU top-%d that differs from the CPU's at M*N = %d", bad, M, firstBad, k, M*N)
	}
}
