//go:build amd64

package linalg

import (
	"fmt"
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
)

// BenchmarkMatmulBTW4A8TilePrefill covers w4a8TileRows at Qwen2.5-1.5B prefill shapes
// (gate K=1536 N=8960, down K=8960 N=1536), M=32 and M=512, on one worker and on 12
// workers: the AVX2 tile (unpackW4A8RowI16AVX2 + dotW4A8Tile4RowW16AVX2 over
// w4a8TilePanelBytes activation panels), or on an AVX-512 VNNI core the tiles of
// w4a8TileRowsVNNI.
func BenchmarkMatmulBTW4A8TilePrefill(b *testing.B) {
	if !cpufeat.HasAVX2 {
		b.Skip("no canonical W4A8 tile runs on this host")
	}
	rng := rand.New(rand.NewPCG(41, 47))
	for _, sh := range []struct {
		name string
		K, N int
	}{{"gate", 1536, 8960}, {"down", 8960, 1536}} {
		w := make([]float32, sh.N*sh.K)
		for i := range w {
			w[i] = float32(rng.NormFloat64())
		}
		packed, wScales := QuantizeGroupsInt4(w, sh.N, sh.K, 32)
		for _, M := range []int{32, 512} {
			a := make([]float32, M*sh.K)
			for i := range a {
				a[i] = float32(rng.NormFloat64())
			}
			dst := make([]float32, M*sh.N)
			for _, workers := range []int{1, 12} {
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
