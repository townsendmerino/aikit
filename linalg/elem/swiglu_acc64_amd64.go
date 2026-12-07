//go:build amd64

package elem

import "github.com/townsendmerino/aikit/v2/internal/cpufeat"

// swigluAcc64AVX2 writes whole blocks of four and returns how many elements it wrote; see swiglu_acc64_amd64.s.
// Only safe when cpufeat.HasAVX2.
//
//go:noescape
func swigluAcc64AVX2(gate, up *float32, n4 int) (done int)

// swigluAcc64Blocks runs SwiGLUAcc64's vector step and returns how many elements it wrote.
func swigluAcc64Blocks(gate, up []float32) int {
	if !cpufeat.HasAVX2 || len(gate) < 4 {
		return 0
	}
	return swigluAcc64AVX2(&gate[0], &up[0], len(gate)/4)
}
