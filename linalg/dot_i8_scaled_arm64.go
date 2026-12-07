//go:build arm64

package linalg

import "github.com/townsendmerino/aikit/v2/internal/cpufeat"

// i8GroupDots32SDOT is in dot_i8_scaled_arm64.s: for each of nBlocks blocks of 256 elements, the eight 32-element int8 dots,
// in group order. Integer-exact; DotProd cores only.
//
//go:noescape
func i8GroupDots32SDOT(a, b *int8, nBlocks int, out *int32)

// i8GroupChunk is how many 32-element groups one pass covers; their integer dots live on the stack.
const i8GroupChunk = 256

// dotI8Scaled32 is sum_g aS[g] * sum_{k in group g} a[k]*b[k] over groups of 32; len(a) must be a multiple of 32. On a DotProd
// core the group dots come from i8GroupDots32SDOT (whole 256-element blocks) and an int32 loop (the rest), and the f32
// accumulation is dotI8Scaled32Go's line in its order, so the result is bit-identical (TestDotI8Scaled32_arm64BitIdentical).
func dotI8Scaled32(a, b []int8, aS []float32) float32 {
	if !cpufeat.HasDotProd {
		return dotI8Scaled32Go(a, b, aS)
	}
	var gs [i8GroupChunk]int32
	nG := len(a) / 32
	var acc float32
	for g0 := 0; g0 < nG; g0 += i8GroupChunk {
		n := min(i8GroupChunk, nG-g0)
		nb := n / 8
		if nb > 0 {
			i8GroupDots32SDOT(&a[g0*32], &b[g0*32], nb, &gs[0])
		}
		for t := nb * 8; t < n; t++ {
			var isum int32
			for k := (g0 + t) * 32; k < (g0+t)*32+32; k++ {
				isum += int32(a[k]) * int32(b[k])
			}
			gs[t] = isum
		}
		for t := range n {
			acc += float32(gs[t]) * aS[g0+t]
		}
	}
	return acc
}
