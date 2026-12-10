//go:build amd64

package attn

import "github.com/townsendmerino/aikit/v2/internal/cpufeat"

// fusedScaleMaxAVX2 stores float32(float64(row[s]) * scale) over n4 blocks of four values and returns the largest stored
// value: NaNs passed over, -Inf when there is none, and a zero of either sign for a zero maximum. Only safe when
// cpufeat.HasAVX2.
//
//go:noescape
func fusedScaleMaxAVX2(row *float32, n4 int, scale float64) float32

// fusedSubAVX2 subtracts m from n4 blocks of four values, in float32. Only safe when cpufeat.HasAVX2.
//
//go:noescape
func fusedSubAVX2(row *float32, n4 int, m float32)

// scaleMaxBlocks is scaleMaxAcc64's vector step: seg's whole blocks of four through fusedScaleMaxAVX2. It returns how
// many values it scaled and their maximum as the kernel reports it.
func scaleMaxBlocks(seg []float32, scale float64) (done int, m float32) {
	if !cpufeat.HasAVX2 || len(seg) < 4 {
		return 0, negInf32
	}
	return len(seg) &^ 3, fusedScaleMaxAVX2(&seg[0], len(seg)/4, scale)
}

// subBlocks is subF32's vector step: seg's whole blocks of four through fusedSubAVX2. It returns how many values it took.
func subBlocks(seg []float32, m float32) (done int) {
	if !cpufeat.HasAVX2 || len(seg) < 4 {
		return 0
	}
	fusedSubAVX2(&seg[0], len(seg)/4, m)
	return len(seg) &^ 3
}
