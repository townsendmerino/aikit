package attn

// fusedScaleMaxNEON stores float32(float64(row[s]) * scale) over n4 blocks of four values and returns the largest stored
// value: NaNs passed over, -Inf when there is none, and +0 for a zero maximum whatever the zeros' signs.
//
//go:noescape
func fusedScaleMaxNEON(row *float32, n4 int, scale float64) float32

// fusedSubNEON subtracts m from n4 blocks of four values, in float32.
//
//go:noescape
func fusedSubNEON(row *float32, n4 int, m float32)

// scaleMaxBlocks is scaleMaxAcc64's vector step: seg's whole blocks of four through fusedScaleMaxNEON. It returns how
// many values it scaled and their maximum as the kernel reports it.
func scaleMaxBlocks(seg []float32, scale float64) (done int, m float32) {
	if len(seg) < 4 {
		return 0, negInf32
	}
	return len(seg) &^ 3, fusedScaleMaxNEON(&seg[0], len(seg)/4, scale)
}

// subBlocks is subF32's vector step: seg's whole blocks of four through fusedSubNEON. It returns how many values it took.
func subBlocks(seg []float32, m float32) (done int) {
	if len(seg) < 4 {
		return 0
	}
	fusedSubNEON(&seg[0], len(seg)/4, m)
	return len(seg) &^ 3
}
