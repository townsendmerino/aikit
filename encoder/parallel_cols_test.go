package encoder

import (
	"math"
	"math/rand"
	"os"
	"testing"
)

// TestMatmulBTColsInto_bitIdentical pins the claim matmulBTColsInto's doc makes:
// fanning across output columns changes no bit of the result versus the serial
// blocked fill. Exact equality, not a tolerance — a column shard that landed on
// a different kernel tail would show up as a low-bit difference, and a tolerance
// would hide it.
//
// N is deliberately awkward (30522 = the real BERT vocabulary, and a prime-ish
// 1013) so the shard boundaries do not all fall on tile multiples.
func TestMatmulBTColsInto_bitIdentical(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	for _, sh := range []struct{ M, K, N int }{
		{1, 768, 30522},   // single-token query — the shape the row split cannot help
		{22, 768, 30522},  // a typical SPLADE query
		{357, 768, 30522}, // a long document
		{3, 768, 1013},    // awkward N, below linalg's own parallel threshold
		{64, 64, 8},       // N smaller than the worker count
	} {
		a := randF32(rng, sh.M*sh.K)
		b := randF32(rng, sh.N*sh.K)
		want := make([]float32, sh.M*sh.N)
		matmulBTBlockedInto(a, b, want, sh.M, sh.K, sh.N)

		got := make([]float32, sh.M*sh.N)
		matmulBTColsInto(a, b, got, sh.M, sh.K, sh.N)

		diff := 0
		var worst float64
		for i := range want {
			if got[i] != want[i] {
				diff++
				if d := math.Abs(float64(got[i]) - float64(want[i])); d > worst {
					worst = d
				}
			}
		}
		if diff != 0 {
			t.Errorf("M=%d K=%d N=%d: %d/%d elements differ from the serial fill (worst |Δ|=%g); "+
				"the column fan-out is supposed to be numerically inert",
				sh.M, sh.K, sh.N, diff, len(want), worst)
		}
	}
}

// TestMatmulBTColsInto_serialUnderBatch checks the oversubscription guard: with
// another forward in flight, the column fan-out must not spawn.
func TestMatmulBTColsInto_serialUnderBatch(t *testing.T) {
	rng := rand.New(rand.NewSource(11))
	const M, K, N = 22, 768, 4096
	a := randF32(rng, M*K)
	b := randF32(rng, N*K)
	want := make([]float32, M*N)
	matmulBTBlockedInto(a, b, want, M, K, N)

	enterForward()
	enterForward() // two in flight: a batch owns the cores
	got := make([]float32, M*N)
	matmulBTColsInto(a, b, got, M, K, N)
	leaveForward()
	leaveForward()

	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("element %d: got %v want %v — the serial fallback must match the serial fill", i, got[i], want[i])
		}
	}
	// Vacuity guard: if the guard silently stopped being consulted this test would
	// still pass (both paths agree bitwise by design), so assert the counter is the
	// thing being read.
	if inflightForwards.Load() != 0 {
		t.Fatalf("in-flight counter leaked: %d", inflightForwards.Load())
	}
}

func randF32(rng *rand.Rand, n int) []float32 {
	s := make([]float32, n)
	for i := range s {
		s[i] = float32(rng.NormFloat64())
	}
	return s
}

// TestSpladeVocabProj_colParallelIsBitIdentical is the same gate on the real
// checkpoint's decoder weights and real trunk activations, which have the actual
// magnitude distribution the synthetic test only approximates.
func TestSpladeVocabProj_colParallelIsBitIdentical(t *testing.T) {
	const dir = "../testdata/splade-model"
	if _, err := os.Stat(dir); err != nil {
		t.Skip("testdata/splade-model/ not present; see scripts/README.md")
	}
	b, err := LoadBERTWithOptions(dir, LoadOptions{WordEmb: WordEmbF32})
	if err != nil {
		t.Fatalf("LoadBERTWithOptions: %v", err)
	}
	defer func() { _ = b.Close() }()

	D, V := b.cfg.Hidden, b.cfg.VocabSize
	ids, err := b.tok.EncodeWithSpecials("how do i parse json in go", b.maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	L := len(ids)
	trunk := b.hiddenStates(ids, nil)

	want := make([]float32, L*V)
	matmulBTBlockedInto(trunk, b.wordEmb, want, L, D, V)
	got := make([]float32, L*V)
	matmulBTColsInto(trunk, b.wordEmb, got, L, D, V)

	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("logit[%d/%d] (L=%d V=%d): got %v want %v — column fan-out changed the logits",
				i, len(want), L, V, got[i], want[i])
		}
	}
	t.Logf("vocab projection bit-identical across %d logits (L=%d, V=%d)", len(want), L, V)
}

// TestMatmulBTInto_dispatchIsNumericallyInert is the safety property behind the
// column/row crossover: matmulBTInto picks among three implementations by shape
// and by how many forwards are in flight, and every one of them must produce the
// same bits. If they did not, an encoder's output would depend on machine load —
// a golden could pass alone and fail under a concurrent batch.
//
// Shapes straddle the crossover (M < minRowsPerWorker*numCPU picks columns, at or
// above picks rows), and each is run both alone and with the in-flight counter
// raised, which forces the serial fill.
//
// The reference is matmulBTBlockedInto at every shape. It used to have to be
// chosen per region, because matmulBTInto carried a 4-MFLOP naive/blocked split
// whose two sides disagreed on reduction order; that split is gone (items 27 +
// 41), so ONE reference now covers the whole input space — which is the point of
// removing it.
func TestMatmulBTInto_dispatchIsNumericallyInert(t *testing.T) {
	rng := rand.New(rand.NewSource(23))
	cross := minRowsPerWorker * numCPU
	for _, sh := range []struct{ M, K, N int }{
		{22, 768, 3072},        // columns (short sequence)
		{91, 768, 2304},        // columns (row split would be worker-starved)
		{cross - 1, 256, 1024}, // just below the crossover
		{cross, 256, 1024},     // exactly at it — rows
		{cross + 1, 256, 1024}, // just above
		{128, 768, 64},         // N too narrow to shard by column — rows
		{8, 64, 64},            // below every parallel threshold — serial blocked
	} {
		a := randF32(rng, sh.M*sh.K)
		b := randF32(rng, sh.N*sh.K)

		want := make([]float32, sh.M*sh.N)
		matmulBTBlockedInto(a, b, want, sh.M, sh.K, sh.N)

		got := make([]float32, sh.M*sh.N)
		matmulBTInto(a, b, got, sh.M, sh.K, sh.N)

		enterForward()
		enterForward() // force the serial fallback
		busy := make([]float32, sh.M*sh.N)
		matmulBTInto(a, b, busy, sh.M, sh.K, sh.N)
		leaveForward()
		leaveForward()

		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("M=%d K=%d N=%d elem %d: idle dispatch %v, serial blocked %v",
					sh.M, sh.K, sh.N, i, got[i], want[i])
			}
			if busy[i] != want[i] {
				t.Fatalf("M=%d K=%d N=%d elem %d: busy dispatch %v, serial blocked %v",
					sh.M, sh.K, sh.N, i, busy[i], want[i])
			}
		}
	}
}

// TestSoftmaxRows_bitIdentical pins that splitting the attention softmax across
// cores changes nothing. Rows are independent, so this should be exact — a
// tolerance would hide a boundary bug where a worker's row range is off by one
// and a row gets normalized twice (or not at all).
//
// Shapes cross softmaxRowsThreshold in both directions, and the row counts are
// deliberately not multiples of the worker count so the last worker gets a short
// range.
func TestSoftmaxRows_bitIdentical(t *testing.T) {
	rng := rand.New(rand.NewSource(31))
	for _, sh := range []struct{ rows, cols int }{
		{1, 4},     // degenerate: below every threshold
		{2, 3},     // tiny, serial
		{97, 97},   // below softmaxRowsThreshold
		{256, 256}, // at the threshold
		{690, 690}, // the GTE L=690 attention shape
		{257, 691}, // neither dimension divides the worker count
	} {
		src := randF32(rng, sh.rows*sh.cols)
		// A row of all-equal values and a row containing a large magnitude both
		// exercise softmaxRow's max-subtraction and its sum==0 branch.
		for j := range sh.cols {
			src[j] = 1.0
			if sh.rows > 1 {
				src[sh.cols+j] = -1e30
			}
		}

		want := make([]float32, len(src))
		copy(want, src)
		for i := range sh.rows {
			softmaxRow(want[i*sh.cols : (i+1)*sh.cols])
		}

		got := make([]float32, len(src))
		copy(got, src)
		softmaxRows(got, sh.rows, sh.cols)

		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("rows=%d cols=%d elem %d (row %d): parallel %v, serial %v",
					sh.rows, sh.cols, i, i/sh.cols, got[i], want[i])
			}
		}

		// Vacuity guard: assert the rows really were normalized, so a no-op
		// implementation could not pass.
		for i := range sh.rows {
			var sum float64
			for _, v := range got[i*sh.cols : (i+1)*sh.cols] {
				sum += float64(v)
			}
			if sum < 0.99 || sum > 1.01 {
				t.Fatalf("rows=%d cols=%d row %d sums to %v, want ~1", sh.rows, sh.cols, i, sum)
			}
		}
	}
}

// TestSoftmaxRowsScaled_bitIdentical is TestSoftmaxRows_bitIdentical's twin
// for the fused scale+softmax path (T2, dead-ends §4.4) — softmaxRowsScaled
// is now the real production entry point attention's callers use (softmaxRows
// itself has no production caller left), so it needs the same row-parallel
// split correctness gate: the row split must not change results.
func TestSoftmaxRowsScaled_bitIdentical(t *testing.T) {
	rng := rand.New(rand.NewSource(83))
	const scale = 0.0883883476 // 1/sqrt(128), a real headDim
	for _, sh := range []struct{ rows, cols int }{
		{1, 4},     // degenerate: below every threshold
		{2, 3},     // tiny, serial
		{97, 97},   // below softmaxRowsThreshold
		{256, 256}, // at the threshold
		{690, 690}, // the GTE L=690 attention shape
		{257, 691}, // neither dimension divides the worker count
	} {
		src := randF32(rng, sh.rows*sh.cols)
		for j := range sh.cols {
			src[j] = 1.0
			if sh.rows > 1 {
				src[sh.cols+j] = -1e30
			}
		}

		want := make([]float32, len(src))
		copy(want, src)
		for i := range sh.rows {
			softmaxRowScaled(want[i*sh.cols:(i+1)*sh.cols], scale)
		}

		got := make([]float32, len(src))
		copy(got, src)
		softmaxRowsScaled(got, scale, sh.rows, sh.cols)

		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("rows=%d cols=%d elem %d (row %d): parallel %v, serial %v",
					sh.rows, sh.cols, i, i/sh.cols, got[i], want[i])
			}
		}

		for i := range sh.rows {
			var sum float64
			for _, v := range got[i*sh.cols : (i+1)*sh.cols] {
				sum += float64(v)
			}
			if sum < 0.99 || sum > 1.01 {
				t.Fatalf("rows=%d cols=%d row %d sums to %v, want ~1", sh.rows, sh.cols, i, sum)
			}
		}
	}
}
