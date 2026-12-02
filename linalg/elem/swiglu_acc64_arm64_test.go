package elem

import (
	"math"
	"testing"
)

// TestSwiGLUAcc64_kernelRuns: the NEON kernel itself takes every whole block of in-range gates, and stops before a block holding one
// out-of-range value without writing it. Without this, a kernel that always declined would pass the bit-identity tests.
func TestSwiGLUAcc64_kernelRuns(t *testing.T) {
	const n = 64
	gate, up := make([]float32, n), make([]float32, n)
	fill := func() {
		for i := range gate {
			gate[i], up[i] = float32(i)-31.5, 1
		}
	}
	fill()
	if got := swigluAcc64Blocks(gate, up); got != n {
		t.Fatalf("in-range gates: kernel wrote %d of %d", got, n)
	}
	for _, bad := range []float32{0, 709, float32(math.NaN()), float32(math.Inf(-1))} {
		for _, at := range []int{0, 3, 21, 63} {
			fill()
			gate[at] = bad
			if got, want := swigluAcc64Blocks(gate, up), at/4*4; got != want {
				t.Fatalf("gate[%d]=%v: kernel wrote %d, want %d", at, bad, got, want)
			}
			if next := at / 4 * 4; at != next && gate[next] != float32(next)-31.5 {
				t.Fatalf("gate[%d]=%v: the declined block was written", at, bad)
			}
		}
	}
}
