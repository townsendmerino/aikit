package attn

import (
	"math"
	"testing"
)

// TestSoftmaxExpNEON_takesAndDeclines checks which blocks the kernel itself computes: ordinary ones and ones holding a zero in any lane
// (every row's maximum), but none holding a nonzero value under 2**-28, one past ±708, an infinity or a NaN.
func TestSoftmaxExpNEON_takesAndDeclines(t *testing.T) {
	e28 := float32(math.Ldexp(1, -28))
	for _, c := range []struct {
		v    float32
		take bool
	}{
		{-3, true}, {0, true}, {float32(math.Copysign(0, -1)), true}, {-e28, true}, {-708, true}, {708, true},
		{math.Nextafter32(-e28, 0), false}, {1e-30, false}, {-1e-45, false}, {math.Nextafter32(-708, -800), false}, {math.Nextafter32(708, 800), false},
		{float32(math.Inf(-1)), false}, {float32(math.Inf(1)), false}, {float32(math.NaN()), false},
	} {
		for lane := range 4 {
			row := []float32{-1, -2, -3, -4, -1, -2, -3, -4}
			row[4+lane] = c.v
			done, _, declined := softmaxExpNEON(&row[0], 2, 0, 0)
			if want := map[bool]int{true: 8, false: 4}[c.take]; done != want || declined == c.take {
				t.Errorf("a block with %v in lane %d: done %d, declined %v; want it taken: %v", c.v, lane, done, declined, c.take)
			}
		}
	}
}
