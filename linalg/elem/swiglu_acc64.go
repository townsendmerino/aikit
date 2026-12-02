package elem

import "math"

// SwiGLUAcc64 is the SwiGLU activation with a float64 SiLU: gate[i] = float32(x / (1 + math.Exp(-x))) * up[i], x = float64(gate[i]), in
// place over gate. len(up) must be at least len(gate). Every element is bit-identical to that scalar expression
// (TestSwiGLUAcc64_matchesMathExp, and over every float32 gate in _exhaustiveFloat32Band).
//
// On arm64 four elements run at once, replaying math.Exp's own operations (swiglu_acc64_arm64.s). A block holding a value with |x| outside
// [2**-28, 708], where math.Exp leaves its main path, goes through math.Exp itself. Other architectures run the scalar loop.
func SwiGLUAcc64(gate, up []float32) {
	up = up[:len(gate)]
	for i := 0; i < len(gate); {
		i += swigluAcc64Blocks(gate[i:], up[i:])
		end := min(i+4, len(gate)) // the block the kernel declined, or the tail
		swigluAcc64Scalar(gate[i:end], up[i:end])
		i = end
	}
}

// swigluAcc64Scalar is SwiGLUAcc64's definition, one element at a time.
func swigluAcc64Scalar(gate, up []float32) {
	for i, g := range gate {
		x := float64(g)
		gate[i] = float32(x/(1+math.Exp(-x))) * up[i]
	}
}
