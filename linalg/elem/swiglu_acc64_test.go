package elem

import (
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"testing"
)

func checkSwiGLUAcc64(t *testing.T, gate, up []float32) {
	t.Helper()
	want, got := slices.Clone(gate), slices.Clone(gate)
	for i, g := range want {
		x := float64(g)
		want[i] = float32(x/(1+math.Exp(-x))) * up[i]
	}
	SwiGLUAcc64(got, up)
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) && !(got[i] != got[i] && want[i] != want[i]) {
			t.Fatalf("n=%d i=%d gate=%v (%#x) up=%v: got %v (%#x), want %v (%#x)", len(gate), i, gate[i], math.Float32bits(gate[i]),
				up[i], got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
		}
	}
}

// TestSwiGLUAcc64_matchesMathExp: every length from 0 to 67 and the decode sizes, over normal gates at several scales, and with each special
// value (zeros, subnormals, the block check's two edges, infinities, NaN, and what exp over- and underflows on) in every lane.
func TestSwiGLUAcc64_matchesMathExp(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 84))
	vec := func(n int, scale float64) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(r.NormFloat64() * scale)
		}
		return v
	}
	for n := range 68 {
		checkSwiGLUAcc64(t, vec(n, 3), vec(n, 1))
	}
	for _, n := range []int{4864, 8960, 8191} {
		for _, scale := range []float64{1e-9, 1e-3, 1, 10, 300, 1e6} {
			checkSwiGLUAcc64(t, vec(n, scale), vec(n, 1))
		}
	}
	e28 := float32(math.Ldexp(1, -28))
	special := []float32{0, float32(math.Copysign(0, -1)), 1e-45, 1e-38, e28, math.Nextafter32(e28, 0), math.Nextafter32(e28, 1), 708,
		math.Nextafter32(708, 0), math.Nextafter32(708, 800), 709.5, 709.8, 745, 746, math.MaxFloat32, float32(math.Inf(1)), float32(math.NaN())}
	for _, v := range special {
		for lane := range 12 {
			for _, s := range []float32{v, -v} {
				g := vec(13, 2)
				g[lane] = s
				checkSwiGLUAcc64(t, g, vec(13, 1))
			}
		}
	}
}

// TestSwiGLUAcc64_float32Band checks float32 gates with |x| in [2**-29, 800], both signs: the kernel's whole range and the scalar path on
// either side of it. Every 61st bit pattern by default, every one with AIKIT_EXHAUSTIVE=1 (647,102,464 gates, about 7 s on an M1 Pro).
// up is 1, so the SiLU's own bits are compared.
func TestSwiGLUAcc64_float32Band(t *testing.T) {
	const n = 1 << 16
	step := uint32(61)
	if os.Getenv("AIKIT_EXHAUSTIVE") != "" {
		step = 1
	}
	lo, hi := math.Float32bits(float32(math.Ldexp(1, -29))), math.Float32bits(800)
	gate, up := make([]float32, n), make([]float32, n)
	for i := range up {
		up[i] = 1
	}
	checked := 0
	for _, sign := range []uint32{0, 1 << 31} {
		for b := lo; b <= hi; b += n * step {
			for i := range gate {
				gate[i] = math.Float32frombits(min(b+uint32(i)*step, hi) | sign)
			}
			checkSwiGLUAcc64(t, gate, up)
			checked += n
		}
	}
	t.Logf("%d gates bit-identical (step %d)", checked, step)
}

// BenchmarkSwiGLUAcc64 is one decode token's activation in one layer (4,864 elements, one core): the scalar definition against the kernel.
func BenchmarkSwiGLUAcc64(b *testing.B) {
	const n = 4864
	r := rand.New(rand.NewPCG(2, 84))
	src, up, gate := make([]float32, n), make([]float32, n), make([]float32, n)
	for i := range src {
		src[i], up[i] = float32(r.NormFloat64()*2), float32(r.NormFloat64())
	}
	for _, c := range []struct {
		name string
		fn   func(gate, up []float32)
	}{{"scalar", swigluAcc64Scalar}, {"kernel", SwiGLUAcc64}} {
		b.Run(c.name, func(b *testing.B) {
			for b.Loop() {
				copy(gate, src)
				c.fn(gate, up)
			}
			b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N)/n, "ns/elem")
		})
	}
}
