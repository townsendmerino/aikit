//go:build !arm64 && !amd64

package elem

// swigluAcc64Blocks has no vector step here: SwiGLUAcc64 runs its scalar loop.
func swigluAcc64Blocks(gate, up []float32) int {
	swigluAcc64Scalar(gate, up[:len(gate)])
	return len(gate)
}
