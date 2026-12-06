package elem

import "math"

// SwiGLUAcc64 is the SwiGLU activation with a float64 SiLU: gate[i] = float32(x / (1 + math.Exp(-x))) * up[i], x = float64(gate[i]), in
// place over gate. len(up) must be at least len(gate). Every element is bit-identical to that scalar expression
// (TestSwiGLUAcc64_matchesMathExp and _float32Band).
//
// On arm64 and amd64 (AVX2+FMA) four elements run at once, replaying math.Exp's own operations
// (swiglu_acc64_arm64.s, swiglu_acc64_amd64.s). A block holding a value outside the kernel's main-path
// range goes through math.Exp itself. Other architectures run the scalar loop.
func SwiGLUAcc64(gate, up []float32) {
	up = up[:len(gate)]
	for i := 0; i < len(gate); {
		i += swigluAcc64Blocks(gate[i:], up[i:])
		end := min(i+4, len(gate)) // the block the kernel declined, or the tail
		swigluAcc64Scalar(gate[i:end], up[i:end])
		i = end
	}
}

// swigluAcc64Scalar is SwiGLUAcc64's definition, unrolled by four. len(up) is at least len(gate).
func swigluAcc64Scalar(gate, up []float32) {
	u, i := up[:len(gate)], 0
	for ; i+3 < len(gate); i += 4 {
		g0, g1, g2, g3 := gate[i], gate[i+1], gate[i+2], gate[i+3]
		gate[i] = siluF64(g0) * u[i]
		gate[i+1] = siluF64(g1) * u[i+1]
		gate[i+2] = siluF64(g2) * u[i+2]
		gate[i+3] = siluF64(g3) * u[i+3]
	}
	for ; i < len(gate); i++ {
		gate[i] = siluF64(gate[i]) * u[i]
	}
}

// siluF64 is x / (1 + e^-x) computed in float64 and rounded once.
func siluF64(x float32) float32 {
	x64 := float64(x)
	return float32(x64 / (1 + math.Exp(-x64)))
}
