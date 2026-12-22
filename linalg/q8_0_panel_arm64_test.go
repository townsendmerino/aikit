//go:build arm64

package linalg

import (
	"math"
	"math/rand/v2"
	"testing"
)

// TestQ8_0DotSpanPanel_bitIdentical: the span over panels of any size writes dotQ8_0Go's bits, for any column span and
// for row counts that end inside a panel and leave rows over.
func TestQ8_0DotSpanPanel_bitIdentical(t *testing.T) {
	r := rand.New(rand.NewPCG(33, 34))
	for _, K := range []int{32, 256} {
		for _, M := range []int{1, 4, 7, 33} {
			const N = 5
			rb, raw := Q8_0RowBytes(K), q8_0TestRows(r, N, K)
			a := make([]float32, M*K)
			for i := range a {
				a[i] = float32(r.NormFloat64())
			}
			aq, aS, nG := quantizeActGrouped(nil, q8_0BlockElems, a, M, K)
			for _, panelBytes := range []int{1, 8 * K, 12*K + 1, math.MaxInt} {
				for _, span := range [][2]int{{0, N}, {1, 3}, {4, N}} {
					got := nanSlice(M * N)
					q8_0DotSpanPanel(raw, aq, aS, got, M, K, N, nG, span[0], span[1], panelBytes)
					for m := range M {
						for n := span[0]; n < span[1]; n++ {
							want := dotQ8_0Go(raw[n*rb:(n+1)*rb], aq[m*K:(m+1)*K], aS[m*nG:(m+1)*nG], K)
							if g := got[m*N+n]; math.Float32bits(g) != math.Float32bits(want) {
								t.Fatalf("K=%d M=%d panel=%d span=%v: dst[%d,%d] = %v, dotQ8_0Go %v", K, M, panelBytes, span, m, n, g, want)
							}
						}
					}
				}
			}
		}
	}
}
