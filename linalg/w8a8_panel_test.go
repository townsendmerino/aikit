//go:build arm64 || amd64

package linalg

import (
	"math"
	"math/rand/v2"
	"testing"
)

// nanSlice is an n-long destination in which an output a span skipped stays NaN.
func nanSlice(n int) []float32 {
	d := make([]float32, n)
	for i := range d {
		d[i] = float32(math.NaN())
	}
	return d
}

// TestW8A8TileRectPanel_bitIdentical: the tile over panels of any size, for any column span, writes the bits of the
// one-pair-at-a-time span, for row counts that end inside a panel and leave rows over, a K with a tail the tile does not
// take, and a row whose activation scale is 0.
func TestW8A8TileRectPanel_bitIdentical(t *testing.T) {
	r := rand.New(rand.NewPCG(31, 32))
	tiled := 0
	for _, K := range []int{16, 100, 256} {
		for _, M := range []int{4, 7, 12, 33} {
			const N = 11
			aq, bQ := make([]int8, M*K), make([]int8, N*K)
			for i := range aq {
				aq[i] = int8(r.IntN(255) - 127)
			}
			for i := range bQ {
				bQ[i] = int8(r.IntN(255) - 127)
			}
			aS, bS := make([]float32, M), make([]float32, N)
			for i := range aS {
				aS[i] = 0.01 + r.Float32()
			}
			for i := range bS {
				bS[i] = 0.01 + r.Float32()
			}
			aS[M-2] = 0
			want := nanSlice(M * N)
			w8a8SpanRows(aq, aS, bQ, bS, want, K, N, 0, M, 0, N)
			for _, panelBytes := range []int{1, 4 * K, 8*K + 1, math.MaxInt} {
				for _, span := range [][2]int{{0, N}, {0, 5}, {3, N}, {6, 7}} {
					j0, j1 := span[0], span[1]
					got := nanSlice(M * N)
					mt, jt := w8a8TileRectPanel(aq, aS, bQ, bS, got, M, K, N, j0, j1, panelBytes)
					tiled += mt * (jt - j0)
					for m := range mt {
						for j := j0; j < jt; j++ {
							if i := m*N + j; math.Float32bits(got[i]) != math.Float32bits(want[i]) {
								t.Fatalf("K=%d M=%d panel=%d span=%v: dst[%d,%d] = %v, one pair at a time %v", K, M, panelBytes, span, m, j, got[i], want[i])
							}
						}
					}
				}
			}
		}
	}
	if tiled == 0 {
		t.Skip("this CPU does not take the W8A8 tile")
	}
}

// TestW8A8_rowsMatchAloneAcrossPanels: through matmulBTW8A8Into, with per-row and with per-32 activation scales, a row
// has the same bits in a batch that spans several panels as it has alone.
func TestW8A8_rowsMatchAloneAcrossPanels(t *testing.T) {
	const K = 8960
	M := 3*(w8a8PanelBytes/K) + 1 // more than two panels, and a row the tile leaves over
	for _, N := range []int{4, 9} {
		a, bQ, bS := w8a8PairData(M, K, N, uint64(300+N))
		for _, group := range []int{0, 32} {
			alone := make([]float32, M*N)
			var one Workspace
			one.SetActQuantGroup(group)
			for m := range M {
				matmulBTW8A8Into(&one, a[m*K:(m+1)*K], bQ, bS, alone[m*N:(m+1)*N], 1, K, N)
			}
			for _, workers := range []int{1, 3} {
				var ws Workspace
				ws.SetActQuantGroup(group)
				ws.SetThreshold(1)
				ws.SetWorkers(workers)
				got := nanSlice(M * N)
				matmulBTW8A8Into(&ws, a, bQ, bS, got, M, K, N)
				if i := firstBitDiff(got, alone); i >= 0 {
					t.Errorf("N=%d group=%d workers=%d: dst[%d,%d] = %v in the batch, %v alone", N, group, workers, i/N, i%N, got[i], alone[i])
				}
			}
		}
	}
}
