//go:build amd64

package linalg

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/aikit/internal/cpufeat"
)

// q4kTileInputs builds M activation rows quantized per 32, their sums and asumf, as matmulQ4K does.
func q4kTileInputs(r *rand.Rand, M, K int, sat bool) (aq []int8, aS []float32, sums []int32, asumf []float32) {
	a := make([]float32, M*K)
	for i := range a {
		a[i] = float32(r.NormFloat64())
		if sat {
			a[i] = -1
		}
	}
	a[K/2] = 300
	nG := K / q4kGroup
	aq, aS = make([]int8, M*K), make([]float32, M*nG)
	QuantizeActivationsGroupedInto(aq, aS, a, M, K, q4kGroup)
	sums = make([]int32, M*nG)
	q4kActSums(aq, sums, M, K)
	asumf = make([]float32, M*nG)
	for i := range asumf {
		asumf[i] = aS[i] * float32(sums[i])
	}
	return aq, aS, sums, asumf
}

// TestDotQ4KTile4Row_bitIdenticalToDot asserts that the 4-row Q4_K tile gives each row dotQ4KAVX2's bits,
// over super-block counts, saturated codes and activations, and distinct rows (a row mix-up changes bits).
func TestDotQ4KTile4Row_bitIdenticalToDot(t *testing.T) {
	if !cpufeat.HasQ4KAVX2 {
		t.Skip("no AVX2 Q4_K kernel")
	}
	r := rand.New(rand.NewPCG(57, 58))
	for _, nSB := range []int{1, 2, 3, 9, 32} {
		for _, sat := range []bool{false, true} {
			K := nSB * qkK
			nG := K / q4kGroup
			row := q4kTestRows(r, 1, K, sat)
			aq, aS, _, asumf := q4kTileInputs(r, 4, K, sat)
			var got [4]float32
			dotQ4KTile4RowAVX2(&row[0], &aq[0], K, &aS[0], &asumf[0], nG*4, &got[0], nSB)
			for m := range 4 {
				want := dotQ4KAVX2(&row[0], &aq[m*K], &aS[m*nG], &asumf[m*nG], nSB)
				if math.Float32bits(got[m]) != math.Float32bits(want) {
					t.Fatalf("nSB=%d sat=%v row %d: tile %v (%#08x), dot %v (%#08x)", nSB, sat, m, got[m], math.Float32bits(got[m]), want, math.Float32bits(want))
				}
			}
		}
	}
}

// TestMatmulQ4K_tileMatchesPerRow asserts that matmulQ4K, which takes M&^3 rows through the tile, gives the
// per-row dotQ4K's bits for every output, on an M with a remainder.
func TestMatmulQ4K_tileMatchesPerRow(t *testing.T) {
	if !cpufeat.HasQ4KAVX2 {
		t.Skip("no AVX2 Q4_K kernel")
	}
	r := rand.New(rand.NewPCG(59, 60))
	const M, K, N = 11, 3 * qkK, 5
	raw := q4kTestRows(r, N, K, false)
	a := make([]float32, M*K)
	for i := range a {
		a[i] = float32(r.NormFloat64())
	}
	got := make([]float32, M*N)
	matmulQ4K(new(Workspace), a, raw, got, M, K, N)
	nG := K / q4kGroup
	aq, aS := make([]int8, M*K), make([]float32, M*nG)
	QuantizeActivationsGroupedInto(aq, aS, a, M, K, q4kGroup)
	sums := make([]int32, M*nG)
	q4kActSums(aq, sums, M, K)
	asumf := make([]float32, M*nG)
	for i := range asumf {
		asumf[i] = aS[i] * float32(sums[i])
	}
	rb := Q4KRowBytes(K)
	for n := range N {
		for m := range M {
			g := m * nG
			want := dotQ4K(raw[n*rb:(n+1)*rb], aq[m*K:m*K+K], aS[g:g+nG], sums[g:g+nG], asumf[g:g+nG], K)
			if math.Float32bits(got[m*N+n]) != math.Float32bits(want) {
				t.Fatalf("dst[%d,%d] = %v, per-row %v", m, n, got[m*N+n], want)
			}
		}
	}
}
