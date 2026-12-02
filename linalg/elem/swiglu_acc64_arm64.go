package elem

// swigluAcc64NEON writes whole blocks of four and returns how many elements it wrote; see swiglu_acc64_arm64.s.
//
//go:noescape
func swigluAcc64NEON(gate, up *float32, n4 int) (done int)

// swigluAcc64Blocks runs SwiGLUAcc64's vector step and returns how many elements it wrote.
func swigluAcc64Blocks(gate, up []float32) int {
	if len(gate) < 4 {
		return 0
	}
	return swigluAcc64NEON(&gate[0], &up[0], len(gate)/4)
}
