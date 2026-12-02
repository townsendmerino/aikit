//go:build arm64

package linalg

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/aikit/internal/cpufeat"
)

// TestQ56K_arm64BitIdentical: on a DotProd core, dotQ5K and dotQ6K (SDOT integer dots, the oracles' f32 lines) equal dotQ5KGo
// and dotQ6KGo bit for bit, on random and saturated rows of 1 to 70 super-blocks (past q4kDotChunk).
func TestQ56K_arm64BitIdentical(t *testing.T) {
	if !cpufeat.HasDotProd {
		t.Skip("no DotProd: the oracles run here")
	}
	r := rand.New(rand.NewPCG(81, 82))
	n5, n6 := 0, 0
	for _, nSB := range []int{1, 2, 3, 7, 12, 31, 32, 33, 64, 70} {
		K := nSB * qkK
		for rep := range 8 {
			sat := rep%2 == 1
			aq, aS, sums, asumf := q4kOracleInputs(r, K, sat)
			raw5 := q5kTestRows(r, 1, K, sat)
			if got, want := dotQ5K(raw5, aq, aS, sums, asumf, K), dotQ5KGo(raw5, aq, aS, sums, K); math.Float32bits(got) != math.Float32bits(want) {
				t.Fatalf("Q5_K nSB=%d rep=%d: kernel %v, Go %v", nSB, rep, got, want)
			}
			n5++
			raw6 := q6kTestRows(r, 1, K, rep%3)
			if got, want := dotQ6K(raw6, aq, aS, K), dotQ6KGo(raw6, aq, aS, K); math.Float32bits(got) != math.Float32bits(want) {
				t.Fatalf("Q6_K nSB=%d rep=%d: kernel %v, Go %v", nSB, rep, got, want)
			}
			n6++
		}
	}
	t.Logf("%d Q5_K and %d Q6_K rows bit-identical", n5, n6)
}

// TestQ56K_arm64MatmulBitIdentical checks both kernels through their callers, matmulQ5K and matmulQ6K at M = 1 and M = 5,
// against the oracle dots called per output, bit for bit.
func TestQ56K_arm64MatmulBitIdentical(t *testing.T) {
	if !cpufeat.HasDotProd {
		t.Skip("no DotProd: the oracles run here")
	}
	r := rand.New(rand.NewPCG(83, 84))
	const N, K = 29, 12 * qkK
	raw5, raw6 := q5kTestRows(r, N, K, false), q6kTestRows(r, N, K, 0)
	for _, M := range []int{1, 5} {
		a := make([]float32, M*K)
		for i := range a {
			a[i] = float32(r.NormFloat64())
		}
		got5, got6 := make([]float32, M*N), make([]float32, M*N)
		matmulQ5K(nil, a, raw5, got5, M, K, N)
		matmulQ6K(nil, a, raw6, got6, M, K, N)
		nG := K / q4kGroup
		aq, aS := make([]int8, M*K), make([]float32, M*nG)
		QuantizeActivationsGroupedInto(aq, aS, a, M, K, q4kGroup)
		sums := make([]int32, M*nG)
		q4kActSums(aq, sums, M, K)
		rb5, rb6 := Q5KRowBytes(K), Q6KRowBytes(K)
		for m := range M {
			for n := range N {
				am, sm, gm := aq[m*K:(m+1)*K], aS[m*nG:(m+1)*nG], sums[m*nG:(m+1)*nG]
				if w := dotQ5KGo(raw5[n*rb5:(n+1)*rb5], am, sm, gm, K); math.Float32bits(got5[m*N+n]) != math.Float32bits(w) {
					t.Fatalf("Q5_K M=%d m=%d n=%d: matmul %v, oracle %v", M, m, n, got5[m*N+n], w)
				}
				if w := dotQ6KGo(raw6[n*rb6:(n+1)*rb6], am, sm, K); math.Float32bits(got6[m*N+n]) != math.Float32bits(w) {
					t.Fatalf("Q6_K M=%d m=%d n=%d: matmul %v, oracle %v", M, m, n, got6[m*N+n], w)
				}
			}
		}
	}
}
