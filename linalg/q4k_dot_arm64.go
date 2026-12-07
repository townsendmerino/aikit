//go:build arm64

package linalg

import (
	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
	"github.com/townsendmerino/aikit/v2/internal/half"
)

// q4kIntDotsSDOT is in q4k_dot_arm64.s: for each of nSB Q4_K super-blocks of row (144 bytes each) against 256 int8 activations
// of aq, the eight 32-weight groups' integer dots, written to out[8·b .. 8·b+8] in group order (low nibbles of qs[32j:32j+32]
// with aq[64j:64j+32], then high nibbles with aq[64j+32:64j+64], for j = 0..3). Integer-exact. DotProd cores only.
//
//go:noescape
func q4kIntDotsSDOT(row *byte, aq *int8, nSB int, out *int32)

// q4kDotChunk is how many super-blocks one assembly call covers; its integer dots live on the stack.
const q4kDotChunk = 32

// dotQ4K is the per-row Q4_K dot. On a DotProd core the integer group dots come from q4kIntDotsSDOT and the f32 combination is
// dotQ4KGo's, expression for expression and in the same order, so the result is bit-identical to dotQ4KGo
// (TestQ4K_arm64BitIdentical). asumf is unused here: the oracle's combination reads sums.
func dotQ4K(row []byte, aq []int8, aS []float32, sums []int32, asumf []float32, K int) float32 {
	if !cpufeat.HasDotProd {
		return dotQ4KGo(row, aq, aS, sums, K)
	}
	var idot [8 * q4kDotChunk]int32
	nSB := K / qkK
	var acc float32
	for b0 := 0; b0 < nSB; b0 += q4kDotChunk {
		n := min(q4kDotChunk, nSB-b0)
		q4kIntDotsSDOT(&row[b0*q4kBlockB], &aq[b0*qkK], n, &idot[0])
		for bi := range n {
			b := b0 + bi
			blk := row[b*q4kBlockB : (b+1)*q4kBlockB]
			d := half.ToF32(u16le(blk[0:]))
			dmin := half.ToF32(u16le(blk[2:]))
			scales := blk[4:16]
			for j := range 4 {
				dl, dh := idot[bi*8+2*j], idot[bi*8+2*j+1]
				g := b*8 + 2*j
				sc1, m1 := q4kScaleMin(2*j, scales)
				sc2, m2 := q4kScaleMin(2*j+1, scales)
				acc += aS[g] * (d*float32(sc1)*float32(dl) - dmin*float32(m1)*float32(sums[g]))
				acc += aS[g+1] * (d*float32(sc2)*float32(dh) - dmin*float32(m2)*float32(sums[g+1]))
			}
		}
	}
	return acc
}

// q4kDot4RowsSDOT is in q4k_dot4_arm64.s: four weight rows, rowBytes apart, against one activation row; out[r] is dotQ4KGo's bits for row r.
//
//go:noescape
func q4kDot4RowsSDOT(w *byte, rowBytes int, aq *int8, aS *float32, sums *int32, out *float32, nSB int)

// q4kDot4Cols computes columns n..n+3 of the one-row dots for activation rows [m0, M), four weight rows a call, and returns 4; it returns 0
// (the caller's one-row dots run) without DotProd or with fewer than four columns left before n1.
func q4kDot4Cols(raw []byte, aq []int8, aS []float32, sums []int32, dst []float32, m0, M, K, N, nG, n, n1 int) int {
	if !cpufeat.HasDotProd || n+4 > n1 {
		return 0
	}
	rb := Q4KRowBytes(K)
	var out [4]float32
	for m := m0; m < M; m++ {
		g := m * nG
		q4kDot4RowsSDOT(&raw[n*rb], rb, &aq[m*K], &aS[g], &sums[g], &out[0], K/qkK)
		copy(dst[m*N+n:m*N+n+4], out[:])
	}
	return 4
}
