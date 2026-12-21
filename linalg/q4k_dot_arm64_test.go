//go:build arm64

package linalg

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
)

// q4kOracleInputs quantizes a random activation row for K and returns what dotQ4K and dotQ4KGo take.
func q4kOracleInputs(r *rand.Rand, K int, sat bool) (aq []int8, aS []float32, sums []int32, asumf []float32) {
	a := make([]float32, K)
	for i := range a {
		a[i] = float32(r.NormFloat64())
		if sat {
			a[i] = -1
		}
	}
	a[K/2] = 300
	nG := K / q4kGroup
	aq, aS = make([]int8, K), make([]float32, nG)
	QuantizeActivationsGroupedInto(aq, aS, a, 1, K, q4kGroup)
	sums = make([]int32, nG)
	q4kActSums(aq, sums, 1, K)
	asumf = make([]float32, nG)
	for i := range asumf {
		asumf[i] = aS[i] * float32(sums[i])
	}
	return aq, aS, sums, asumf
}

// TestQ4K_arm64BitIdentical: on a DotProd core, dotQ4K (SDOT integer dots, the oracle's f32 combination) equals dotQ4KGo bit
// for bit, on random and saturated rows of 1 to 70 super-blocks (past q4kDotChunk, so the chunk boundary is crossed).
func TestQ4K_arm64BitIdentical(t *testing.T) {
	if !cpufeat.HasDotProd {
		t.Skip("no DotProd: dotQ4K is dotQ4KGo here")
	}
	r := rand.New(rand.NewPCG(71, 72))
	checked := 0
	for _, nSB := range []int{1, 2, 3, 7, 12, 31, 32, 33, 64, 70} {
		for _, sat := range []bool{false, true} {
			for range 8 {
				K := nSB * qkK
				raw := q4kTestRows(r, 1, K, sat)
				aq, aS, sums, asumf := q4kOracleInputs(r, K, sat)
				want := dotQ4KGo(raw, aq, aS, sums, K)
				got := dotQ4K(raw, aq, aS, sums, asumf, K)
				if math.Float32bits(got) != math.Float32bits(want) {
					t.Fatalf("nSB=%d sat=%v: kernel %v (%#x), Go %v (%#x)", nSB, sat, got, math.Float32bits(got), want, math.Float32bits(want))
				}
				checked++
			}
		}
	}
	t.Logf("%d rows bit-identical", checked)
}

// TestQ4K_arm64MatmulBitIdentical checks the kernel through its caller: matmulQ4K at M = 1 and M = 5 against the oracle dot
// called per output, bit for bit.
func TestQ4K_arm64MatmulBitIdentical(t *testing.T) {
	if !cpufeat.HasDotProd {
		t.Skip("no DotProd: dotQ4K is dotQ4KGo here")
	}
	r := rand.New(rand.NewPCG(73, 74))
	const N, K = 37, 12 * qkK
	raw := q4kTestRows(r, N, K, false)
	for _, M := range []int{1, 5} {
		a := make([]float32, M*K)
		for i := range a {
			a[i] = float32(r.NormFloat64())
		}
		got := make([]float32, M*N)
		matmulQ4K(nil, a, raw, got, M, K, N)
		nG := K / q4kGroup
		aq, aS := make([]int8, M*K), make([]float32, M*nG)
		QuantizeActivationsGroupedInto(aq, aS, a, M, K, q4kGroup)
		sums := make([]int32, M*nG)
		q4kActSums(aq, sums, M, K)
		rb := Q4KRowBytes(K)
		for m := range M {
			for n := range N {
				want := dotQ4KGo(raw[n*rb:(n+1)*rb], aq[m*K:(m+1)*K], aS[m*nG:(m+1)*nG], sums[m*nG:(m+1)*nG], K)
				if math.Float32bits(got[m*N+n]) != math.Float32bits(want) {
					t.Fatalf("M=%d m=%d n=%d: matmul %v, oracle %v", M, m, n, got[m*N+n], want)
				}
			}
		}
	}
}

// TestQ4KDot4Rows_bitIdentical asserts that the four-rows-a-lane kernel gives each row dotQ4KGo's bits, called directly over 1 to 70
// super-blocks with random and saturated rows (each of the four rows different, so a lane mix-up changes bits), and through matmulQ4K
// at M = 1 and 3 for N with and without a remainder of four, on one worker and on several.
func TestQ4KDot4Rows_bitIdentical(t *testing.T) {
	if !cpufeat.HasDotProd {
		t.Skip("no DotProd: every column runs dotQ4KGo here")
	}
	r := rand.New(rand.NewPCG(91, 92))
	for _, nSB := range []int{1, 2, 3, 7, 12, 31, 32, 33, 70} {
		for _, sat := range []bool{false, true} {
			K := nSB * qkK
			raw := q4kTestRows(r, 4, K, sat)
			aq, aS, sums, _ := q4kOracleInputs(r, K, sat)
			var got [4]float32
			q4kDot4RowsSDOT(&raw[0], Q4KRowBytes(K), &aq[0], &aS[0], &sums[0], &got[0], nSB)
			for row := range 4 {
				want := dotQ4KGo(raw[row*Q4KRowBytes(K):(row+1)*Q4KRowBytes(K)], aq, aS, sums, K)
				if math.Float32bits(got[row]) != math.Float32bits(want) {
					t.Fatalf("nSB=%d sat=%v row %d: kernel %v (%#x), Go %v (%#x)", nSB, sat, row, got[row], math.Float32bits(got[row]), want, math.Float32bits(want))
				}
			}
		}
	}
	for _, N := range []int{1, 3, 4, 5, 8, 37} {
		for _, M := range []int{1, 3} {
			const K = 12 * qkK
			raw := q4kTestRows(r, N, K, false)
			a := make([]float32, M*K)
			for i := range a {
				a[i] = float32(r.NormFloat64()) * float32(1+i%7)
			}
			nG := K / q4kGroup
			aq, aS, sums := make([]int8, M*K), make([]float32, M*nG), make([]int32, M*nG)
			QuantizeActivationsGroupedInto(aq, aS, a, M, K, q4kGroup)
			q4kActSums(aq, sums, M, K)
			rb := Q4KRowBytes(K)
			for _, workers := range []int{1, 3} {
				var ws Workspace
				ws.SetWorkers(workers)
				ws.SetThreshold(0)
				got := make([]float32, M*N)
				matmulQ4K(&ws, a, raw, got, M, K, N)
				for m := range M {
					for n := range N {
						want := dotQ4KGo(raw[n*rb:(n+1)*rb], aq[m*K:(m+1)*K], aS[m*nG:(m+1)*nG], sums[m*nG:(m+1)*nG], K)
						if math.Float32bits(got[m*N+n]) != math.Float32bits(want) {
							t.Fatalf("N=%d M=%d workers=%d m=%d n=%d: matmul %v, oracle %v", N, M, workers, m, n, got[m*N+n], want)
						}
					}
				}
			}
		}
	}
}

// TestQ56KDot4Rows_bitIdentical asserts that q5kDot4RowsSDOT and q6kDot4RowsSDOT equal dotQ5KGo and dotQ6KGo bit for bit,
// called directly across 1 to 70 super-blocks on random and saturated blocks (every row distinct), and through matmulQ5K /
// matmulQ6K at M = 1 and 3 across N with and without a remainder of four, serial and parallel.
func TestQ56KDot4Rows_bitIdentical(t *testing.T) {
	if !cpufeat.HasDotProd {
		t.Skip("no DotProd: every column runs the Go oracle here")
	}
	r := rand.New(rand.NewPCG(93, 94))
	for _, nSB := range []int{1, 2, 3, 7, 12, 31, 32, 33, 70} {
		K := nSB * qkK
		for _, sat := range []bool{false, true} {
			raw := q5kTestRows(r, 4, K, sat)
			if sat {
				// Make the 4 saturated rows distinct in d/dmin so a lane swap changes bits.
				for row := range 4 {
					kqF16(r, raw[row*Q5KRowBytes(K):])
				}
			}
			aq, aS, sums, _ := q4kOracleInputs(r, K, sat)
			var got [4]float32
			q5kDot4RowsSDOT(&raw[0], Q5KRowBytes(K), &aq[0], &aS[0], &sums[0], &got[0], nSB)
			for row := range 4 {
				want := dotQ5KGo(raw[row*Q5KRowBytes(K):(row+1)*Q5KRowBytes(K)], aq, aS, sums, K)
				if math.Float32bits(got[row]) != math.Float32bits(want) {
					t.Fatalf("Q5K nSB=%d sat=%v row %d: kernel %v (%#x), Go %v (%#x)", nSB, sat, row, got[row], math.Float32bits(got[row]), want, math.Float32bits(want))
				}
			}
		}
		for _, sat := range []int{0, 1, 2} {
			raw := q6kTestRows(r, 4, K, sat)
			aq, aS, _, _ := q4kOracleInputs(r, K, sat == 2)
			var got [4]float32
			q6kDot4RowsSDOT(&raw[0], Q6KRowBytes(K), &aq[0], &aS[0], &got[0], nSB)
			for row := range 4 {
				want := dotQ6KGo(raw[row*Q6KRowBytes(K):(row+1)*Q6KRowBytes(K)], aq, aS, K)
				if math.Float32bits(got[row]) != math.Float32bits(want) {
					t.Fatalf("Q6K nSB=%d sat=%d row %d: kernel %v (%#x), Go %v (%#x)", nSB, sat, row, got[row], math.Float32bits(got[row]), want, math.Float32bits(want))
				}
			}
		}
	}
	for _, N := range []int{1, 3, 4, 5, 8, 37} {
		for _, M := range []int{1, 3} {
			const K = 12 * qkK
			raw5 := q5kTestRows(r, N, K, false)
			raw6 := q6kTestRows(r, N, K, 0)
			a := make([]float32, M*K)
			for i := range a {
				a[i] = float32(r.NormFloat64()) * float32(1+i%7)
			}
			nG := K / q4kGroup
			aq, aS, sums := make([]int8, M*K), make([]float32, M*nG), make([]int32, M*nG)
			QuantizeActivationsGroupedInto(aq, aS, a, M, K, q4kGroup)
			q4kActSums(aq, sums, M, K)
			rb5, rb6 := Q5KRowBytes(K), Q6KRowBytes(K)
			for _, workers := range []int{1, 3} {
				var ws Workspace
				ws.SetWorkers(workers)
				ws.SetThreshold(0)
				got5, got6 := make([]float32, M*N), make([]float32, M*N)
				matmulQ5K(&ws, a, raw5, got5, M, K, N)
				matmulQ6K(&ws, a, raw6, got6, M, K, N)
				for m := range M {
					for n := range N {
						want5 := dotQ5KGo(raw5[n*rb5:(n+1)*rb5], aq[m*K:(m+1)*K], aS[m*nG:(m+1)*nG], sums[m*nG:(m+1)*nG], K)
						if math.Float32bits(got5[m*N+n]) != math.Float32bits(want5) {
							t.Fatalf("Q5K N=%d M=%d workers=%d m=%d n=%d: matmul %v, oracle %v", N, M, workers, m, n, got5[m*N+n], want5)
						}
						want6 := dotQ6KGo(raw6[n*rb6:(n+1)*rb6], aq[m*K:(m+1)*K], aS[m*nG:(m+1)*nG], K)
						if math.Float32bits(got6[m*N+n]) != math.Float32bits(want6) {
							t.Fatalf("Q6K N=%d M=%d workers=%d m=%d n=%d: matmul %v, oracle %v", N, M, workers, m, n, got6[m*N+n], want6)
						}
					}
				}
			}
		}
	}
}
