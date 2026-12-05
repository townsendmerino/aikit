package ann

import (
	"math"
	"math/rand/v2"
	"testing"
)

// TestFlatBinary_overqueryProductCannotWrap: k·overquery is bounded by division,
// so an overquery whose product with k wraps to a small or negative int still
// takes the exact path and returns k hits. math.MaxInt/2 + 1 is 2^62 on a
// 64-bit target and 2^30 on a 32-bit one; times 4 or 8 it wraps either way.
func TestFlatBinary_overqueryProductCannotWrap(t *testing.T) {
	rng := rand.New(rand.NewPCG(2, 3))
	vecs := randUnitSet(rng, 100, 64)
	const over = math.MaxInt/2 + 1
	for name, q := range map[string]func(k int) []Hit{
		"FlatBinary":   func(k int) []Hit { return NewFlatBinaryOverquery(vecs, over).Query(vecs[0], k) },
		"FlatBinaryI8": func(k int) []Hit { return NewFlatBinaryI8Overquery(vecs, over).Query(vecs[0], k) },
	} {
		for _, k := range []int{3, 4, 8} {
			if got := q(k); len(got) != k {
				t.Errorf("%s overquery=%d: Query(k=%d) returned %d hits, want %d", name, over, k, len(got), k)
			}
		}
	}
}
