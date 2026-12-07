//go:build arm64

package linalg

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
)

// TestDotI8Scaled32_arm64BitIdentical: on a DotProd core, dotI8Scaled32 equals dotI8Scaled32Go bit for bit for K from one group
// to past two chunks, including K with a partial 256-element block, on random and saturated codes.
func TestDotI8Scaled32_arm64BitIdentical(t *testing.T) {
	if !cpufeat.HasDotProd {
		t.Skip("no DotProd: the oracle runs here")
	}
	r := rand.New(rand.NewPCG(91, 92))
	checked := 0
	for _, nG := range []int{1, 7, 8, 9, 96, 255, 256, 257, 300, 520} {
		K := nG * 32
		for rep := range 6 {
			a, b, aS := make([]int8, K), make([]int8, K), make([]float32, nG)
			for i := range K {
				a[i], b[i] = int8(r.IntN(255)-127), int8(r.IntN(255)-127)
				if rep == 5 {
					a[i], b[i] = -127, -127
				}
			}
			for g := range aS {
				aS[g] = float32(r.NormFloat64()) * 1e-3
			}
			got, want := dotI8Scaled32(a, b, aS), dotI8Scaled32Go(a, b, aS)
			if math.Float32bits(got) != math.Float32bits(want) {
				t.Fatalf("nG=%d rep=%d: kernel %v, Go %v", nG, rep, got, want)
			}
			checked++
		}
	}
	t.Logf("%d dots bit-identical", checked)
}

// TestW8A8Grouped_arm64MatmulBitIdentical checks the kernel through its caller, matmulW8A8Grouped at M = 1 and M = 3, against
// the reference grouped matmul, bit for bit.
func TestW8A8Grouped_arm64MatmulBitIdentical(t *testing.T) {
	if !cpufeat.HasDotProd {
		t.Skip("no DotProd: the oracle runs here")
	}
	r := rand.New(rand.NewPCG(93, 94))
	const N, K = 41, 3072
	bQ, bS := make([]int8, N*K), make([]float32, N)
	for i := range bQ {
		bQ[i] = int8(r.IntN(255) - 127)
	}
	for i := range bS {
		bS[i] = float32(r.Float64()) * 1e-2
	}
	for _, M := range []int{1, 3} {
		a := make([]float32, M*K)
		for i := range a {
			a[i] = float32(r.NormFloat64())
		}
		got, want := make([]float32, M*N), make([]float32, M*N)
		matmulW8A8Grouped(nil, 32, a, bQ, bS, got, M, K, N)
		matmulW8A8GroupedRef(nil, 32, a, bQ, bS, want, M, K, N)
		for i := range got {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("M=%d i=%d: matmul %v, reference %v", M, i, got[i], want[i])
			}
		}
	}
}
