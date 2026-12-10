package attn

import (
	"math"
	"math/rand/v2"
	"testing"
)

// softmaxPreludeRows is the rows both prelude tests run: every length up to 70 so each block count and each tail of the
// vector step is reached, values across the float32 range, and the special values a score row can hold.
func softmaxPreludeRows() [][]float32 {
	rng := rand.New(rand.NewPCG(21, 22))
	nan := float32(math.NaN())
	inf := float32(math.Inf(1))
	negZero := float32(math.Copysign(0, -1))
	special := []float32{0, negZero, nan, inf, -inf, math.SmallestNonzeroFloat32, -math.SmallestNonzeroFloat32, math.MaxFloat32, -math.MaxFloat32, 1, -1}
	var rows [][]float32
	for n := range 71 {
		for _, spread := range []int{2, 30, 120} {
			row := make([]float32, n)
			for i := range row {
				row[i] = float32((rng.Float64()*2 - 1) * math.Exp2(float64(rng.IntN(2*spread+1)-spread)))
			}
			rows = append(rows, row)
			if n > 0 {
				sp := append([]float32(nil), row...)
				for range 1 + n/3 {
					sp[rng.IntN(n)] = special[rng.IntN(len(special))]
				}
				rows = append(rows, sp)
			}
		}
	}
	// Rows whose maximum is a zero: the sign is that of the first zero, wherever it sits and whatever follows it.
	for _, n := range []int{1, 3, 4, 5, 8, 9, 33} {
		for first := range n {
			for _, lead := range []float32{negZero, 0} {
				row := make([]float32, n)
				for i := range row {
					switch {
					case i < first:
						row[i] = -float32(i + 1)
					case i == first:
						row[i] = lead
					default:
						row[i] = []float32{0, negZero, -2, nan}[rng.IntN(4)]
					}
				}
				rows = append(rows, row)
			}
		}
	}
	return rows
}

// hasScaleMaxKernel reports whether scaleMaxBlocks runs a vector kernel on this CPU: it takes a four-value row whole.
func hasScaleMaxKernel() bool {
	done, _ := scaleMaxBlocks(make([]float32, 4), 1)
	return done == 4
}

func sameBits32(a, b []float32) int {
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return i
		}
	}
	return -1
}

// TestFusedScaleMax_matchesScalarLoop holds scaleMaxAcc64, on arm64 the fusedScaleMaxNEON kernel, on amd64
// fusedScaleMaxAVX2, and the tail and zero-sign steps around it, bit-identical to the fused tile's scalar loop: every
// stored value and the maximum.
//
// Break-it-first (CONTRIBUTING.md): a reference that multiplies in float32 instead of widening must differ on some row,
// and where the vector step runs its own maximum must differ from the loop's on some row with a zero maximum, which is
// what the zero-sign step in scaleMaxAcc64 is there to settle.
func TestFusedScaleMax_matchesScalarLoop(t *testing.T) {
	loop := func(seg []float32, mul func(x float32) float32) float32 {
		m := float32(math.Inf(-1))
		for j := range seg {
			seg[j] = mul(seg[j])
			if seg[j] > m {
				m = seg[j]
			}
		}
		return m
	}
	narrowSeen, zeroSeen, n := 0, 0, 0
	for _, scale := range []float64{1 / math.Sqrt(64), 0.125, 1, -0.5, 3.7e10, 1e-30, 1 / math.Sqrt(96)} {
		widened := func(x float32) float32 { return float32(float64(x) * scale) }
		narrow := func(x float32) float32 { return x * float32(scale) }
		for _, src := range softmaxPreludeRows() {
			n++
			want := append([]float32(nil), src...)
			wantMax := loop(want, widened)
			got := append([]float32(nil), src...)
			gotMax := scaleMaxAcc64(got, scale)
			if i := sameBits32(got, want); i >= 0 {
				t.Fatalf("scale=%g len=%d: stored value %d is %08x, the loop stores %08x (input %08x)",
					scale, len(src), i, math.Float32bits(got[i]), math.Float32bits(want[i]), math.Float32bits(src[i]))
			}
			if math.Float32bits(gotMax) != math.Float32bits(wantMax) {
				t.Fatalf("scale=%g len=%d: maximum %08x, the loop finds %08x; row %v", scale, len(src), math.Float32bits(gotMax), math.Float32bits(wantMax), src)
			}
			nar := append([]float32(nil), src...)
			if narMax := loop(nar, narrow); sameBits32(nar, want) >= 0 || math.Float32bits(narMax) != math.Float32bits(wantMax) {
				narrowSeen++
			}
			blk := append([]float32(nil), src...)
			if done, m := scaleMaxBlocks(blk, scale); done == len(src) && done > 0 && math.Float32bits(m) != math.Float32bits(wantMax) {
				zeroSeen++
			}
		}
	}
	if narrowSeen == 0 {
		t.Fatal("a float32 multiply matched the widened one on every row: the rows cannot tell the two apart")
	}
	if hasScaleMaxKernel() && zeroSeen == 0 {
		t.Fatal("the vector step's maximum matched the loop's on every row: no row reaches the zero-sign step")
	}
	t.Logf("%d rows; a float32 multiply seen on %d, the vector step's zero sign on %d", n, narrowSeen, zeroSeen)
}

// TestFusedSub_matchesScalarLoop holds subF32, on arm64 the fusedSubNEON kernel, on amd64 fusedSubAVX2, and its tail, bit-identical to the loop
// `seg[j] -= m`. Break-it-first: subtracting in float64 and narrowing must differ on some row, so the rows tell a
// float32 subtraction from a wider one.
func TestFusedSub_matchesScalarLoop(t *testing.T) {
	wideSeen, n := 0, 0
	for _, m := range []float32{0, float32(math.Copysign(0, -1)), 1.5, -3.25e-7, 8.1e20, float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.NaN())} {
		for _, src := range softmaxPreludeRows() {
			n++
			want := append([]float32(nil), src...)
			for j := range want {
				want[j] -= m
			}
			got := append([]float32(nil), src...)
			subF32(got, m)
			if i := sameBits32(got, want); i >= 0 {
				t.Fatalf("m=%g len=%d: value %d is %08x, the loop stores %08x (input %08x)",
					m, len(src), i, math.Float32bits(got[i]), math.Float32bits(want[i]), math.Float32bits(src[i]))
			}
			wide := append([]float32(nil), src...)
			for j := range wide {
				wide[j] = float32(float64(wide[j]) - float64(m)*(1+0x1p-40))
			}
			if sameBits32(wide, want) >= 0 {
				wideSeen++
			}
		}
	}
	if wideSeen == 0 {
		t.Fatal("a subtraction of a float64 neighbour of m matched on every row: the rows cannot tell the subtrahend's low bits")
	}
	t.Logf("%d rows; a wider subtrahend seen on %d", n, wideSeen)
}
