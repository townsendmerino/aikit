//go:build arm64

package linalg

import (
	"github.com/townsendmerino/aikit/internal/cpufeat"
	"github.com/townsendmerino/aikit/internal/half"
)

// kquantNative stays false on arm64: the SDOT integer dots below speed up the Go oracle's path without changing what
// KQuantNative reports to callers.
func kquantNative() bool { return false }

// q5kIntDotsSDOT and q6kIntDotsSDOT are in q56k_dot_arm64.s. q5k writes eight int32 group dots per super-block (Q4_K's order);
// q6k writes sixteen 16-element partial dots per super-block, out[16·b + 2(4h+c) + {0, 1}]. Integer-exact; DotProd cores only.
//
//go:noescape
func q5kIntDotsSDOT(row *byte, aq *int8, nSB int, out *int32)

//go:noescape
func q6kIntDotsSDOT(row *byte, aq *int8, nSB int, out *int32)

// dotQ5K is the per-row Q5_K dot. On a DotProd core the integer group dots come from q5kIntDotsSDOT and the f32 combination is
// dotQ5KGo's, expression for expression and in the same order, so the result is bit-identical (TestQ56K_arm64BitIdentical).
func dotQ5K(row []byte, aq []int8, aS []float32, sums []int32, asumf []float32, K int) float32 {
	if !cpufeat.HasDotProd {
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

// dotQ6K is the per-row Q6_K dot. On a DotProd core the 16-element partial dots come from q6kIntDotsSDOT; the int8 sub-scales are
// applied in int32 (exact) and the f32 line is dotQ6KGo's, so the result is bit-identical (TestQ56K_arm64BitIdentical).
func dotQ6K(row []byte, aq []int8, aS []float32, K int) float32 {
	if !cpufeat.HasDotProd {
		return dotQ6KGo(row, aq, aS, K)
	}
	var part [16 * q4kDotChunk]int32
	nSB := K / qkK
	var acc float32
	for b0 := 0; b0 < nSB; b0 += q4kDotChunk {
		n := min(q4kDotChunk, nSB-b0)
		q6kIntDotsSDOT(&row[b0*q6kBlockB], &aq[b0*qkK], n, &part[0])
		for bi := range n {
			b := b0 + bi
			blk := row[b*q6kBlockB : (b+1)*q6kBlockB]
			d := half.ToF32(u16le(blk[208:]))
			for h := range 2 {
				for c := range 4 {
					s0, s1 := part[bi*16+2*(4*h+c)], part[bi*16+2*(4*h+c)+1]
					sc := blk[192+8*h+2*c:]
					isum := int32(int8(sc[0]))*s0 + int32(int8(sc[1]))*s1
					acc += aS[b*8+4*h+c] * d * float32(isum)
				}
			}
		}
	}
	return acc
}
