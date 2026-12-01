//go:build arm64

package linalg

import (
	"fmt"
	"math/rand/v2"
	"testing"
)

// BenchmarkMatmulBTW4A8Row4TilePrefill times the arm64 row4 W4A8 tile (the CPU's int4 prefill path on a DotProd
// core) at prefill shapes: the Qwen2.5 0.5B's gate (K 896, N 4864) and down (K 4864, N 896) at M = 32, 512 and
// 2,048 rows, on one worker and on six (the M1 Pro's P-cores). The activation is quantized inside each call.
func BenchmarkMatmulBTW4A8Row4TilePrefill(b *testing.B) {
	if !row4Usable() {
		b.Skip("no DotProd")
	}
	rng := rand.New(rand.NewPCG(41, 43))
	for _, sh := range []struct {
		name string
		K, N int
	}{{"gate", 896, 4864}, {"down", 4864, 896}} {
		w := make([]float32, sh.N*sh.K)
		for i := range w {
			w[i] = float32(rng.NormFloat64())
		}
		packed, wScales := QuantizeGroupsInt4(w, sh.N, sh.K, 32)
		r4 := RepackW4A8Row4(packed, sh.N, sh.K, 32)
		s4 := repackW4A8Row4Scales(wScales, sh.N, sh.K, 32)
		for _, M := range []int{32, 512, 2048} {
			a := make([]float32, M*sh.K)
			for i := range a {
				a[i] = float32(rng.NormFloat64())
			}
			dst := make([]float32, M*sh.N)
			for _, workers := range []int{1, 6} {
				b.Run(fmt.Sprintf("%s/M%d/w%d", sh.name, M, workers), func(b *testing.B) {
					var ws Workspace
					ws.SetWorkers(workers)
					b.ResetTimer()
					for b.Loop() {
						matmulBTW4A8Row4TileInto(&ws, a, r4, s4, dst, M, sh.K, sh.N, 32)
					}
					macs := int64(M) * int64(sh.K) * int64(sh.N)
					b.ReportMetric(float64(macs)/(float64(b.Elapsed().Nanoseconds())/float64(b.N)), "GMAC/s")
				})
			}
		}
	}
}
