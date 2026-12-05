//go:build darwin

package encmetal

import (
	"math"
	"math/rand"
	"testing"
)

// worstRel is the largest relative difference between dst and ref (absolute where |ref| < 1).
func worstRel(dst []float32, ref []float64) float64 {
	worst := 0.0
	for i := range ref {
		if r := math.Abs(float64(dst[i])-ref[i]) / math.Max(math.Abs(ref[i]), 1); !(r <= worst) {
			worst = r
		}
	}
	return worst
}

// TestEncMetal_q8AddressReusedByAnotherWeight pins that the resident-weight cache serves an
// entry only to the weight it was built from. The backend outlives models and holds no
// reference to their weights, so a second model's weight of the same shape can arrive at the
// address a released one had. That is staged here, without relying on the allocator, by
// overwriting one backing array: first a weight whose codes change and whose scales do not,
// then one whose scales change and whose codes do not.
func TestEncMetal_q8AddressReusedByAnotherWeight(t *testing.T) {
	b := mustBackend(t)
	defer b.Close()
	rng := rand.New(rand.NewSource(21))
	const M, K, N = 128, 768, 768
	const bar = 2e-4
	a := randF(rng, M*K)
	codesA, codesB := randQ8(rng, N*K), randQ8(rng, N*K)
	scalesA, scalesC := make([]float32, N), make([]float32, N)
	for i := range scalesA {
		scalesA[i], scalesC[i] = 0.003, 0.003+0.0001*float32(i%7)
	}
	w := make([]int8, N*K) // the one address every "model" below is loaded at
	dst := make([]float32, M*N)
	run := func(what string, codes []int8, scales []float32) {
		t.Helper()
		copy(w, codes)
		if !b.MatmulBTQ8(dst, a, w, scales, M, K, N) {
			t.Fatalf("%s: declined", what)
		}
		if r := worstRel(dst, cpuQ8Ref(a, codes, scales, M, K, N)); !(r <= bar) {
			t.Fatalf("%s: worst relative Δ %.3g against its own weights (bar %g) — served another weight's product", what, r, bar)
		}
	}

	run("first weight", codesA, scalesA)
	bufs, _ := b.dev.LedgerLen()
	run("other codes, same scales, same address", codesB, scalesA)
	run("same codes, other scales, same address", codesB, scalesC)
	if got, _ := b.dev.LedgerLen(); got != bufs {
		t.Errorf("device holds %d buffers after two replacements, %d before: a replaced weight's buffer was not released", got, bufs)
	}
	if len(b.q8) != 1 {
		t.Errorf("cache holds %d entries for one address, want 1", len(b.q8))
	}

	// The weight that is still there must still be a hit: same device buffer, nothing allocated.
	resident := b.q8[q8key(w)].buf
	run("unchanged weight again", codesB, scalesC)
	if b.q8[q8key(w)].buf != resident {
		t.Error("an unchanged weight was dequantized again instead of served from the cache")
	}
}

// TestEncMetal_growSurvivesARefusedAllocation pins grow's state when the device refuses the
// larger buffer: the old one is released, so the backend must hold no buffer and no capacity
// afterwards, and the next device-sized call must allocate afresh and compute correctly.
func TestEncMetal_growSurvivesARefusedAllocation(t *testing.T) {
	b := mustBackend(t)
	defer b.Close()
	rng := rand.New(rand.NewSource(31))
	const M, K, N = 128, 768, 768
	a, w := randF(rng, M*K), randF(rng, N*K)
	ref := refMatmulBT(a, w, M, K, N)
	dst := make([]float32, M*N)
	b.MatmulBT(a, w, dst, M, K, N)
	if b.aCap != M*K {
		t.Fatalf("setup: aCap is %d, want %d (did the device path run?)", b.aCap, M*K)
	}

	// The call gpuMatmul makes, under the recover it makes it under, at a size no device grants.
	refused := func() (panicked bool) {
		defer func() { panicked = recover() != nil }()
		b.grow(&b.aBuf, &b.aCap, 1<<44)
		return false
	}()
	if !refused {
		t.Fatal("a 64 TiB allocation was not refused; this test needs a refused allocation")
	}
	if b.aCap != 0 || b.aBuf.Len() != 0 {
		t.Fatalf("after a refused grow the backend still claims a buffer (cap %d, len %d) that grow released", b.aCap, b.aBuf.Len())
	}

	for i := range dst {
		dst[i] = float32(math.NaN())
	}
	b.MatmulBT(a, w, dst, M, K, N)
	if b.aCap != M*K {
		t.Errorf("the call after a refused grow left aCap at %d, want %d (device path not taken)", b.aCap, M*K)
	}
	if r := worstRel(dst, ref); !(r <= 3e-4) {
		t.Errorf("the call after a refused grow is wrong: worst relative Δ %.3g", r)
	}
}
