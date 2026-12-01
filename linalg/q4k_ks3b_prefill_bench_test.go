package linalg

import (
	"fmt"
	"math/rand/v2"
	"testing"
)

// BenchmarkKS3bQ4KPrefill times matmulQ4K at phi3-mini's prefill shapes: the fused gate‖up (K 3072, N 16384)
// and down (K 8192, N 3072), at M = 32 and 512 rows, on one worker and on 16. GMAC/s per cell.
func BenchmarkKS3bQ4KPrefill(b *testing.B) {
	r := rand.New(rand.NewPCG(61, 62))
	for _, sh := range []struct {
		name string
		K, N int
	}{{"gateup", 3072, 16384}, {"down", 8192, 3072}} {
		raw := q4kTestRows(r, sh.N, sh.K, false)
		for _, M := range []int{32, 512} {
			a := make([]float32, M*sh.K)
			for i := range a {
				a[i] = float32(r.NormFloat64())
			}
			dst := make([]float32, M*sh.N)
			for _, workers := range []int{1, 16} {
				b.Run(fmt.Sprintf("%s/M%d/w%d", sh.name, M, workers), func(b *testing.B) {
					var ws Workspace
					ws.SetWorkers(workers)
					b.ResetTimer()
					for b.Loop() {
						matmulQ4K(&ws, a, raw, dst, M, sh.K, sh.N)
					}
					macs := int64(M) * int64(sh.K) * int64(sh.N)
					b.ReportMetric(float64(macs)/(float64(b.Elapsed().Nanoseconds())/float64(b.N)), "GMAC/s")
				})
			}
		}
	}
}
