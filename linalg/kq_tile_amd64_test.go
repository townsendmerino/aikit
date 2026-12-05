//go:build amd64

package linalg

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/aikit/internal/cpufeat"
)

// matmulQ4K through the amd64 tile gives dotQ4K's bits at every output, for row counts the tile takes whole, in part
// (a remainder of 1 to 3 rows) and across panels, and for several worker counts.
func TestMatmulQ4K_amd64TileBitIdentical(t *testing.T) {
	if !cpufeat.HasQ4KAVX2 {
		t.Skip("CPU lacks AVX2+F16C; the tile is not taken")
	}
	r := rand.New(rand.NewPCG(7, 8))
	defer func(p int) { kqPanelBytes = p }(kqPanelBytes)
	for _, K := range []int{256, 3072} {
		for _, N := range []int{1, 3, 17} {
			raw := q4kTestRows(r, N, K, false)
			for _, M := range []int{4, 5, 7, 8, 33, 67} {
				a := make([]float32, M*K)
				for i := range a {
					a[i] = float32(r.NormFloat64()) * float32(1+i%5)
				}
				want := make([]float32, M*N)
				kqTileOff = true
				matmulQ4K(nil, a, raw, want, M, K, N)
				kqTileOff = false
				for _, pb := range []int{1, 128 << 10} {
					kqPanelBytes = pb
					for _, width := range []int{1, 4} {
						ws := new(Workspace)
						ws.SetWorkers(width)
						ws.SetThreshold(1)
						got := make([]float32, M*N)
						matmulQ4K(ws, a, raw, got, M, K, N)
						for i := range got {
							if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
								t.Fatalf("K %d N %d M %d panel %d width %d: out[%d] = %v, one-row dot %v", K, N, M, pb, width, i, got[i], want[i])
							}
						}
					}
				}
			}
		}
	}
}

// The int16 sums cannot saturate: codes all 15 against activations all ±127, the largest each lane can reach.
func TestMatmulQ4K_amd64TileExtremes(t *testing.T) {
	if !cpufeat.HasQ4KAVX2 {
		t.Skip("CPU lacks AVX2+F16C; the tile is not taken")
	}
	const M, K, N = 8, 512, 2
	raw := q4kTestRows(rand.New(rand.NewPCG(1, 1)), N, K, true)
	for _, sign := range []float32{1, -1} {
		a := make([]float32, M*K)
		for i := range a {
			a[i] = sign
		}
		want, got := make([]float32, M*N), make([]float32, M*N)
		kqTileOff = true
		matmulQ4K(nil, a, raw, want, M, K, N)
		kqTileOff = false
		matmulQ4K(nil, a, raw, got, M, K, N)
		if fmt.Sprint(got) != fmt.Sprint(want) {
			t.Fatalf("sign %v: tile %v, one-row dot %v", sign, got, want)
		}
	}
}

// BenchmarkQ4KTile is matmulQ4K at phi3-mini's K on one core: the one-row dots (row), the tile (tile), and the tile without
// L2 panels (tilenp); the W16 cases run the same on 16 workers, where the panels' point, the shared L3, applies.
func BenchmarkQ4KTile(b *testing.B) {
	r := rand.New(rand.NewPCG(103, 104))
	const K, N = 3072, 2048
	raw := q4kTestRows(r, N, K, false)
	for _, M := range []int{32, 512} {
		a, dst := make([]float32, M*K), make([]float32, M*N)
		for i := range a {
			a[i] = float32(r.NormFloat64())
		}
		for _, arm := range []string{"row", "tile", "tilenp"} {
			for _, w := range []int{1, 16} {
				name := fmt.Sprintf("%s/M%d", arm, M)
				if w > 1 {
					name = fmt.Sprintf("%s/M%d/W%d", arm, M, w)
				}
				b.Run(name, func(b *testing.B) {
					defer func(p int) { kqTileOff, kqPanelBytes = false, p }(kqPanelBytes)
					kqTileOff = arm == "row"
					if arm == "tilenp" {
						kqPanelBytes = math.MaxInt
					}
					ws := serialWS()
					if w > 1 {
						ws = new(Workspace)
						ws.SetWorkers(w)
					}
					for b.Loop() {
						matmulQ4K(ws, a, raw, dst, M, K, N)
					}
					b.ReportMetric(float64(M*K*N)*float64(b.N)/float64(b.Elapsed().Nanoseconds()), "GMAC/s")
				})
			}
		}
	}
}
