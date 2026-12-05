package regex

import (
	"math/rand/v2"
	"testing"
)

// naiveAttachStart is the definition attachWalk.start must reproduce: walk up
// from line i while the line above attaches.
func naiveAttachStart(i int, attaches []bool) int {
	b := i
	for b > 0 && attaches[b-1] {
		b--
	}
	return b
}

// TestAttachWalk_matchesNaiveAndIsLinear: over random line patterns, the
// resumed walk returns the same boundary as the plain walk for every
// definition, and tests each line's attach predicate at most once in total.
// The all-attach, all-definition pattern is the one the plain walk takes
// quadratically.
func TestAttachWalk_matchesNaiveAndIsLinear(t *testing.T) {
	check := func(name string, attaches, isDef []bool) {
		t.Helper()
		calls := 0
		w := attachWalk{prevDef: -1}
		pred := func(k int) bool { calls++; return attaches[k] }
		for i := range isDef {
			if !isDef[i] {
				continue
			}
			if got, want := w.start(i, pred), naiveAttachStart(i, attaches); got != want {
				t.Fatalf("%s: definition at line %d snapped to %d, want %d", name, i, got, want)
			}
		}
		if calls > len(isDef) {
			t.Fatalf("%s: %d attach tests over %d lines, want at most one per line", name, calls, len(isDef))
		}
	}
	const n = 4000
	allTrue := make([]bool, n)
	for i := range allTrue {
		allTrue[i] = true
	}
	check("every line both", allTrue, allTrue)
	for seed := uint64(0); seed < 2000; seed++ {
		rng := rand.New(rand.NewPCG(seed, 0xa77))
		m := rng.IntN(60)
		attaches, isDef := make([]bool, m), make([]bool, m)
		pa, pd := rng.IntN(5), rng.IntN(5)
		for i := range m {
			attaches[i] = rng.IntN(5) < pa
			isDef[i] = rng.IntN(5) < pd
		}
		check("random", attaches, isDef)
	}
}
