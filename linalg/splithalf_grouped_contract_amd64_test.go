//go:build amd64

package linalg

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

// TestWeightMatSplitHalf_groupedActivationsContract pins what WeightMat.MatmulBTW4A8Into documents about the split-half
// form against the canonical form of the same weight:
//
//   - per-row activation scales (group 0): bit-identical, the kernel choice never moves a result;
//   - per-32 activation scales: each form deterministic and independent of the worker count, and the two forms within
//     float-accumulation distance of each other (relative error below 1e-6), but NOT bit-identical: the split-half
//     grouped kernel keeps two f32 accumulators per column, the canonical grouped kernel one.
func TestWeightMatSplitHalf_groupedActivationsContract(t *testing.T) {
	if !splitHalfUsable() {
		t.Skip("split-half AVX2 kernel not usable on this CPU")
	}
	r := rand.New(rand.NewPCG(41, 42))
	sawDiff, maxErr := false, 0.0
	for _, K := range []int{64, 256, 896} {
		for _, N := range []int{12, 64} {
			for _, M := range []int{1, 3} {
				a := agRandMat(r, M*K)
				a[K/3] = 300 // an outlier, so per-group and per-row genuinely differ
				canon := QuantizeInt4(agRandMat(r, N*K), N, K, 32)
				split := canon
				if !split.RepackInt4SplitHalf() {
					t.Skip("split-half repack declined")
				}
				for _, g := range []int{0, 32} {
					tag := fmt.Sprintf("K=%d N=%d M=%d actGroup=%d", K, N, M, g)
					run := func(w *WeightMat, workers int) []float32 {
						var ws Workspace
						ws.SetActQuantGroup(g)
						if workers > 1 {
							ws.SetThreshold(0)
							ws.SetWorkers(workers)
						} else {
							ws.SetThreshold(1 << 30)
						}
						dst := make([]float32, M*N)
						w.MatmulBTW4A8Into(&ws, a, dst, M)
						return dst
					}
					c1, s1 := run(&canon, 1), run(&split, 1)
					for _, workers := range []int{2, 3, 8} {
						if i := firstBitDiff(run(&canon, workers), c1); i >= 0 {
							t.Errorf("%s canonical: workers=%d differs from serial at %d", tag, workers, i)
						}
						if i := firstBitDiff(run(&split, workers), s1); i >= 0 {
							t.Errorf("%s split-half: workers=%d differs from serial at %d", tag, workers, i)
						}
					}
					i := firstBitDiff(s1, c1)
					if g == 0 && i >= 0 {
						t.Errorf("%s: split-half dst[%d] = %v, canonical %v; per-row activations must be bit-identical", tag, i, s1[i], c1[i])
					}
					if g == 32 {
						sawDiff = sawDiff || i >= 0
						e := agRelErr(s1, c1)
						maxErr = max(maxErr, e)
						if e > 1e-6 || math.IsNaN(e) {
							t.Errorf("%s: split-half vs canonical rel err %.3g, want <= 1e-6", tag, e)
						}
					}
				}
			}
		}
	}
	// The doc says the grouped forms are NOT bit-identical; if they ever become so, the doc should say so instead.
	t.Logf("grouped split-half vs canonical: differ in bits on some shape: %v; largest rel err %.3g", sawDiff, maxErr)
}
