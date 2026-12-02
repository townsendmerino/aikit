package attn

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// softmaxExpRef is the scalar loop SoftmaxExpAcc64 must match bit for bit.
func softmaxExpRef(row []float32, shift float64) float64 {
	var sum float64
	for s, v := range row {
		e := math.Exp(float64(v) - shift)
		row[s] = float32(e)
		sum += e
	}
	return sum
}

// TestSoftmaxExpAcc64_matchesMathExp holds every stored value and the sum bit-identical to the scalar math.Exp loop: rows of every
// length to 37 and longer, values across the softmax's range (shifted scores at or below zero) and well outside it, so blocks the
// vector path declines (NaN, ±Inf, overflow, subnormal and zero results) and blocks it takes interleave.
func TestSoftmaxExpAcc64_matchesMathExp(t *testing.T) {
	rng := rand.New(rand.NewPCG(37, 41))
	gens := map[string]func() float32{
		"softmax": func() float32 { return float32(-30 * rng.Float64()) },
		"wide":    func() float32 { return float32(-700 + 1400*rng.Float64()) },
		"edges":   func() float32 { return float32(-708.5 + rng.Float64()*2) },
		"tiny":    func() float32 { return float32(rng.NormFloat64() * 1e-6) },
		"specials": func() float32 {
			sp := []float32{float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1)), -800, 710, 709.5, -708.5, -745, -720, 0, float32(math.Copysign(0, -1)), 708.9, -707.9}
			if rng.IntN(3) == 0 {
				return sp[rng.IntN(len(sp))]
			}
			return float32(-20 * rng.Float64())
		},
	}
	for name, gen := range gens {
		for _, n := range append([]int{0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 37}, 1000, 3900) {
			for _, shift := range []float64{0, 3.75, -1.5, 12.0000001} {
				row := make([]float32, n)
				for i := range row {
					row[i] = gen()
				}
				want := slices.Clone(row)
				wantSum := softmaxExpRef(want, shift)
				got := slices.Clone(row)
				gotSum := SoftmaxExpAcc64(got, shift)
				if math.Float64bits(gotSum) != math.Float64bits(wantSum) && !(math.IsNaN(gotSum) && math.IsNaN(wantSum)) {
					t.Fatalf("%s n=%d shift=%v: sum %x, want %x", name, n, shift, math.Float64bits(gotSum), math.Float64bits(wantSum))
				}
				for i := range got {
					if math.Float32bits(got[i]) != math.Float32bits(want[i]) && !(got[i] != got[i] && want[i] != want[i]) {
						t.Fatalf("%s n=%d shift=%v value %d (in %v): %x, want %x", name, n, shift, i, row[i], math.Float32bits(got[i]), math.Float32bits(want[i]))
					}
				}
			}
		}
	}
}

// TestSoftmaxExpAcc64_exhaustiveFloat32Band checks every float32 in [-40, 0] (the softmax's working band) one by one against
// math.Exp, in blocks so the vector path takes them.
func TestSoftmaxExpAcc64_exhaustiveFloat32Band(t *testing.T) {
	if testing.Short() {
		t.Skip("exhaustive band: skipped in -short")
	}
	const blk = 4096
	row, ref := make([]float32, blk), make([]float32, blk)
	n := 0
	lo, hi := math.Float32bits(float32(math.Copysign(0, -1))), math.Float32bits(-40)
	flush := func() {
		copy(ref, row[:n])
		ws := softmaxExpRef(ref[:n], 0)
		gs := SoftmaxExpAcc64(row[:n], 0)
		if math.Float64bits(gs) != math.Float64bits(ws) {
			t.Fatalf("block sum %x, want %x", math.Float64bits(gs), math.Float64bits(ws))
		}
		for i := range n {
			if math.Float32bits(row[i]) != math.Float32bits(ref[i]) {
				t.Fatalf("value %d: %x, want %x", i, math.Float32bits(row[i]), math.Float32bits(ref[i]))
			}
		}
		n = 0
	}
	for b := lo; b <= hi; b++ { // negative floats: bits grow as the value falls
		row[n] = math.Float32frombits(b)
		if n++; n == blk {
			flush()
		}
	}
	flush()
}

// TestSoftmaxExpAcc64_eachExpBits compares every exp's own float64 bits with math.Exp's, which the sum over a long row rounds away: the
// other three values of a block are -700, whose exps vanish beside any exp of a value above -600, so the returned sum is that one exp.
// Each value goes through every lane.
func TestSoftmaxExpAcc64_eachExpBits(t *testing.T) {
	rng := rand.New(rand.NewPCG(53, 59))
	e28 := float32(math.Ldexp(1, -28))
	vals := []float32{0, float32(math.Copysign(0, -1)), -e28, e28, math.Nextafter32(-e28, 0), math.Nextafter32(-e28, -1), -1e-30, 1e-45, -0.34657359, 0.34657359, -1, 1, 700, -599}
	for range 200000 {
		vals = append(vals, float32(-30*rng.Float64()), float32(-600+1200*rng.Float64()), float32(rng.NormFloat64()*1e-7))
	}
	for _, v := range vals {
		for lane := range 4 {
			row := [4]float32{-700, -700, -700, -700}
			row[lane] = v
			got, want := SoftmaxExpAcc64(row[:], 0), math.Exp(float64(v))
			if math.Float64bits(got) != math.Float64bits(want) {
				t.Fatalf("exp(%v) (%#x) in lane %d: %x, want %x", v, math.Float32bits(v), lane, math.Float64bits(got), math.Float64bits(want))
			}
		}
	}
}
