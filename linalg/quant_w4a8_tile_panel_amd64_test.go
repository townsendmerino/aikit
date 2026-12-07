//go:build amd64

package linalg

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
)

// TestW4A8TileRowsPanel_bitIdenticalAcrossPanels asserts that taking the activation rows in panels (the
// w4a8TilePanelBytes bound) changes no output bit: every panel size from one 4-row block upward, against one
// panel holding all M rows, on a ragged K (a partial last group) and on an odd M (the remainder rows are the
// caller's and must stay untouched).
func TestW4A8TileRowsPanel_bitIdenticalAcrossPanels(t *testing.T) {
	if !cpufeat.HasAVX2 || cpufeat.HasAVX512VNNIVL {
		t.Skip("the AVX2 tile does not run on this host")
	}
	r := rand.New(rand.NewPCG(3, 5))
	for _, sh := range []struct{ M, K, N int }{{37, 96 + 5, 7}, {64, 512, 9}, {12, 4864, 3}} {
		M, K, N := sh.M, sh.K, sh.N
		nGroups, bpr := groupsFor(K, 32)
		aq := make([]int8, M*K)
		for i := range aq {
			aq[i] = int8(r.IntN(255) - 127)
		}
		aScales := make([]float32, M)
		for i := range aScales {
			aScales[i] = float32(r.Float64()) * 0.02
		}
		aScales[5] = 0 // a zero-scale row takes its own branch
		w4 := make([]byte, N*bpr)
		for i := range w4 {
			w4[i] = byte(r.IntN(256))
		}
		wScales := make([]float32, N*nGroups)
		for i := range wScales {
			wScales[i] = float32(r.NormFloat64()) * 0.01
		}
		want := make([]float32, M*N)
		for i := range want {
			want[i] = -1
		}
		w4a8TileRowsPanel(aq, aScales, w4, wScales, want, M, K, N, 32, nGroups, bpr, 0, N, math.MaxInt/2)
		for _, rows := range []int{4, 8, 12, 20, 36} {
			got := make([]float32, M*N)
			for i := range got {
				got[i] = -1
			}
			n := w4a8TileRowsPanel(aq, aScales, w4, wScales, got, M, K, N, 32, nGroups, bpr, 0, N, rows*K)
			if n != M&^3 {
				t.Fatalf("M=%d K=%d panel %d rows: took %d rows, want %d", M, K, rows, n, M&^3)
			}
			for i := range got {
				if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
					t.Fatalf("M=%d K=%d panel %d rows: dst[%d] = %v, one panel gives %v", M, K, rows, i, got[i], want[i])
				}
			}
		}
	}
}
