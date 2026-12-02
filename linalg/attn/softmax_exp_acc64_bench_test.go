package attn

import (
	"math/rand/v2"
	"testing"
)

// BenchmarkSoftmaxExpAcc64 times the softmax exponent pass over a 3,900-score row (decode at depth 3,900), shifted scores in
// [-30, 0]: "vector" is SoftmaxExpAcc64, "scalar" the math.Exp loop it replaces. Sub-benchmarks run vector, scalar, scalar, vector so
// -count repeats an A B B A block. SetBytes is the row's bytes.
func BenchmarkSoftmaxExpAcc64(b *testing.B) {
	const n = 3900
	rng := rand.New(rand.NewPCG(43, 47))
	src := make([]float32, n)
	for i := range src {
		src[i] = float32(-30 * rng.Float64())
	}
	row := make([]float32, n)
	var sink float64
	vec := func(b *testing.B) {
		b.SetBytes(4 * n)
		for range b.N {
			copy(row, src)
			sink += SoftmaxExpAcc64(row, 0)
		}
	}
	sca := func(b *testing.B) {
		b.SetBytes(4 * n)
		for range b.N {
			copy(row, src)
			sink += softmaxExpRef(row, 0)
		}
	}
	b.Run("1-vector", vec)
	b.Run("2-scalar", sca)
	b.Run("3-scalar", sca)
	b.Run("4-vector", vec)
	_ = sink
}
