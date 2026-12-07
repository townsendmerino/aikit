//go:build arm64

package linalg

import "github.com/townsendmerino/aikit/v2/internal/cpufeat"

// dotI8NEON returns Σ a[i]*b[i] as int32 over the first n int8 elements (n a
// multiple of 16), via NEON SMULL/SADALP (base ARMv8 — no DotProd dependency).
// Implemented in dot_i8_arm64.s.
//
//go:noescape
func dotI8NEON(a, b *int8, n int) int32

// dotI8SDOT is the same dot, via the ARMv8.2 DotProd SDOT instruction (~4× fewer
// vector ops than the SMULL/SADALP path). Only safe to call on a DotProd-capable
// core — gated by cpufeat.HasDotProd. Implemented in dot_i8dp_arm64.s.
//
//go:noescape
func dotI8SDOT(a, b *int8, n int) int32

// dotI8 is the int8×int8→int32 inner product for the W8A8 matmul: the 16-multiple
// bulk runs in the best NEON kernel this CPU supports (SDOT if present, else
// SMULL/SADALP), the remainder falls to the scalar reference. Output is identical
// to dotI8Scalar (integer arithmetic — exact) regardless of the path taken.
func dotI8(a, b []int8) int32 {
	n := len(a)
	if n < 16 {
		return dotI8Scalar(a, b)
	}
	n16 := n &^ 15
	var s int32
	if cpufeat.HasDotProd {
		s = dotI8SDOT(&a[0], &b[0], n16)
	} else {
		s = dotI8NEON(&a[0], &b[0], n16)
	}
	for k := n16; k < n; k++ {
		s += int32(a[k]) * int32(b[k])
	}
	return s
}
