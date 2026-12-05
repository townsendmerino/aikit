package elem

import (
	"math"
	"testing"
)

// TestSoftmaxContract_allMinusInfIsUniform: a row of nothing but −Inf has max −Inf, so v − max is NaN for every element;
// the contract still documents a uniform row, and bit-identity across architectures. Every softmax contract entry, and
// the scalar reference itself, must give exactly 1/n, through the vector body (n ≥ 4, n ≥ 8) and the scalar tail alike.
// On arm64, where the float→int conversion of NaN is 0 rather than INT32_MIN, the unguarded kernels produce NaN here.
func TestSoftmaxContract_allMinusInfIsUniform(t *testing.T) {
	ninf := float32(math.Inf(-1))
	for _, n := range []int{1, 2, 3, 4, 5, 8, 9, 16, 17} {
		src := make([]float32, n)
		for i := range src {
			src[i] = ninf
		}
		u := float32(1) / float32(n)
		for name, fn := range map[string]func(dst, src []float32){
			"softmaxRowContract":           softmaxRowContract,
			"softmaxContractImpl":          softmaxContractImpl,
			"SoftmaxRowContractInto":       SoftmaxRowContractInto,
			"SoftmaxRowScaledContractInto": func(dst, src []float32) { SoftmaxRowScaledContractInto(dst, src, 0.125) },
			"in place": func(dst, src []float32) {
				copy(dst, src)
				SoftmaxRowContractInto(dst, dst)
			},
		} {
			dst := make([]float32, n)
			fn(dst, src)
			for i, v := range dst {
				if math.Float32bits(v) != math.Float32bits(u) {
					t.Errorf("%s n=%d all −Inf: dst[%d] = %v, want uniform %v", name, n, i, v, u)
					break
				}
			}
		}
	}
}

// TestSoftmaxContract_minusInfMaxWithNaNUnchanged: the all −Inf guard claims only rows whose every element is −Inf, and
// writes nothing otherwise. A row whose max is −Inf but which also holds a NaN is not one: it goes through the kernels
// exactly as it did before the guard existed.
func TestSoftmaxContract_minusInfMaxWithNaNUnchanged(t *testing.T) {
	ninf, nan := float32(math.Inf(-1)), float32(math.NaN())
	src := []float32{ninf, nan, ninf, ninf, ninf, ninf, ninf, ninf, ninf}
	dst := make([]float32, len(src))
	if softmaxRowAllMinusInf(dst, src, ninf) {
		t.Fatal("softmaxRowAllMinusInf claimed a row holding a NaN")
	}
	for i := range dst {
		if dst[i] != 0 {
			t.Fatalf("softmaxRowAllMinusInf wrote dst[%d] = %v for a row it did not claim", i, dst[i])
		}
	}
}
