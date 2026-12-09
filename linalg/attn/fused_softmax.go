package attn

import "math"

var negInf32 = float32(math.Inf(-1))

// scaleMaxAcc64 is the fused tile's scale pass over one row's visible scores: it replaces each seg[j] with
// float32(float64(seg[j]) * scale) and returns their maximum, as the loop
//
//	m := -Inf; for j { seg[j] = float32(float64(seg[j]) * scale); if seg[j] > m { m = seg[j] } }
//
// finds it: a NaN is never the maximum, an empty or all-NaN seg gives -Inf, and a zero maximum has the sign of the first
// zero in seg. Stored values and the result are bit-identical to that loop (TestFusedScaleMax_matchesScalarLoop).
func scaleMaxAcc64(seg []float32, scale float64) float32 {
	done, m := scaleMaxBlocks(seg, scale)
	for j := done; j < len(seg); j++ {
		seg[j] = float32(float64(seg[j]) * scale)
		if seg[j] > m {
			m = seg[j]
		}
	}
	if m == 0 {
		// The vector maximum does not keep which of two zeros came first, and the loop above keeps the first: every
		// value here is a NaN or at most zero, so that is the first value equal to zero.
		for _, x := range seg {
			if x == 0 {
				return x
			}
		}
	}
	return m
}

// subF32 subtracts m from every value of seg, in float32: bit-identical to the loop `seg[j] -= m`.
func subF32(seg []float32, m float32) {
	for j := subBlocks(seg, m); j < len(seg); j++ {
		seg[j] -= m
	}
}
