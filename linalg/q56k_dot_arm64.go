//go:build arm64

package linalg

import (
	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
	"github.com/townsendmerino/aikit/v2/internal/half"
)

//go:noescape
func q5kIntDotsSDOT(row *byte, aq *int8, nSB int, out *int32)

//go:noescape
func q6kIntDotsSDOT(row *byte, aq *int8, nSB int, out *int32)

func kquantNative() bool { return cpufeat.HasDotProd }

// dotQ5K is the per-row Q5_K dot on arm64: integer group dots come from q5kIntDotsSDOT on DotProd cores and
// the f32 combination matches dotQ5KGo expression for expression (bit-identical).
func dotQ5K(row []byte, aq []int8, aS []float32, sums []int32, asumf []float32, K int) float32 {
	if !cpufeat.HasDotProd || K < qkK {
		return dotQ5KGo(row, aq, aS, sums, K)
	}
	var idot [8 * q4kDotChunk]int32
	nSB := K / qkK
	var acc float32
	for b0 := 0; b0 < nSB; b0 += q4kDotChunk {
		n := min(q4kDotChunk, nSB-b0)
		q5kIntDotsSDOT(&row[b0*q5kBlockB], &aq[b0*qkK], n, &idot[0])
		for bi := range n {
			b := b0 + bi
			blk := row[b*q5kBlockB : (b+1)*q5kBlockB]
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

// dotQ6K is the per-row Q6_K dot on arm64: integer 16-element sub-group dots come from q6kIntDotsSDOT on DotProd
// cores and the f32 combination matches dotQ6KGo expression for expression (bit-identical).
func dotQ6K(row []byte, aq []int8, aS []float32, K int) float32 {
	if !cpufeat.HasDotProd || K < qkK {
		return dotQ6KGo(row, aq, aS, K)
	}
	var idot [16 * q4kDotChunk]int32
	nSB := K / qkK
	var acc float32
	for b0 := 0; b0 < nSB; b0 += q4kDotChunk {
		n := min(q4kDotChunk, nSB-b0)
		q6kIntDotsSDOT(&row[b0*q6kBlockB], &aq[b0*qkK], n, &idot[0])
		for bi := range n {
			b := b0 + bi
			blk := row[b*q6kBlockB : (b+1)*q6kBlockB]
			d := half.ToF32(u16le(blk[208:]))
			for h := range 2 {
				for c := range 4 {
					s0 := idot[bi*16+8*h+2*c]
					s1 := idot[bi*16+8*h+2*c+1]
					sc := blk[192+8*h+2*c:]
					isum := int32(int8(sc[0]))*s0 + int32(int8(sc[1]))*s1
					acc += aS[b*8+4*h+c] * d * float32(isum)
				}
			}
		}
	}
	return acc
}

// q5kDot4RowsSDOT is in q56k_dot4_arm64.s: four Q5_K weight rows, rowBytes apart, against one activation row;
// out[r] is dotQ5KGo's bits for row r.
//
//go:noescape
func q5kDot4RowsSDOT(w *byte, rowBytes int, aq *int8, aS *float32, sums *int32, out *float32, nSB int)

// q6kDot4RowsSDOT is in q56k_dot4_arm64.s: four Q6_K weight rows, rowBytes apart, against one activation row;
// out[r] is dotQ6KGo's bits for row r.
//
//go:noescape
func q6kDot4RowsSDOT(w *byte, rowBytes int, aq *int8, aS *float32, out *float32, nSB int)

// q5kDot4Cols computes columns n..n+3 of the one-row Q5_K dots for activation rows [m0, M), four weight rows a call,
// and returns 4; it returns 0 without DotProd or with fewer than four columns left before n1.
func q5kDot4Cols(raw []byte, aq []int8, aS []float32, sums []int32, dst []float32, m0, M, K, N, nG, n, n1 int) int {
	if !cpufeat.HasDotProd || K < qkK || n+4 > n1 {
		return 0
	}
	rb := Q5KRowBytes(K)
	var out [4]float32
	for m := m0; m < M; m++ {
		g := m * nG
		q5kDot4RowsSDOT(&raw[n*rb], rb, &aq[m*K], &aS[g], &sums[g], &out[0], K/qkK)
		copy(dst[m*N+n:m*N+n+4], out[:])
	}
	return 4
}

// q6kDot4Cols computes columns n..n+3 of the one-row Q6_K dots for activation rows [m0, M), four weight rows a call,
// and returns 4; it returns 0 without DotProd or with fewer than four columns left before n1.
func q6kDot4Cols(raw []byte, aq []int8, aS []float32, dst []float32, m0, M, K, N, nG, n, n1 int) int {
	if !cpufeat.HasDotProd || K < qkK || n+4 > n1 {
		return 0
	}
	rb := Q6KRowBytes(K)
	var out [4]float32
	for m := m0; m < M; m++ {
		g := m * nG
		q6kDot4RowsSDOT(&raw[n*rb], rb, &aq[m*K], &aS[g], &out[0], K/qkK)
		copy(dst[m*N+n:m*N+n+4], out[:])
	}
	return 4
}
