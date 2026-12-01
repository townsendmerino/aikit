package linalg

import (
	"fmt"
	"math/rand/v2"
	"testing"
)

// BenchmarkKS3W4A8Prefill times the canonical W4A8 path at prefill shapes: the Qwen2.5 0.5B's gate (K 896,
// N 4864) and down (K 4864, N 896) projections at M = 32, 512 and 2,048 rows (the CPU prefill chunk is 2,048),
// on one worker and on 16. The activation is quantized inside each call, as goinfer's down projection does.
// It reports GMAC/s, so a rate that falls with M at a fixed shape reads directly.
func BenchmarkKS3W4A8Prefill(b *testing.B) {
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
		for _, M := range []int{32, 512, 2048} {
			a := make([]float32, M*sh.K)
			for i := range a {
				a[i] = float32(rng.NormFloat64())
			}
			dst := make([]float32, M*sh.N)
			for _, workers := range []int{1, 16} {
				b.Run(fmt.Sprintf("%s/M%d/w%d", sh.name, M, workers), func(b *testing.B) {
					var ws Workspace
					ws.SetWorkers(workers)
					b.ResetTimer()
					for b.Loop() {
						matmulBTW4A8Into(&ws, a, packed, wScales, dst, M, sh.K, sh.N, 32)
					}
					macs := int64(M) * int64(sh.K) * int64(sh.N)
					b.ReportMetric(float64(macs)/(float64(b.Elapsed().Nanoseconds())/float64(b.N)), "GMAC/s")
				})
			}
		}
	}
}
