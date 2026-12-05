package accum

import (
	"math"
	"testing"
)

// TestAccum_generationWrapClearsBeyondLen: a generation wrap during a Get for a
// small n must also clear the stamps beyond n that an earlier, larger index left
// in the pooled backing array; otherwise a later Get for the larger n reaches the
// stale generation again and Add takes the doc for already touched. The wrap
// needs 2^32 Gets, so the test sets gen directly to stand in for them.
func TestAccum_generationWrapClearsBeyondLen(t *testing.T) {
	// Hold one accumulator across the sequence; sync.Pool normally hands the same
	// object back on the same goroutine, but that is not guaranteed.
	get := func(n int, want *Accum) *Accum {
		for range 1000 {
			a := Get(n)
			if want == nil || a == want {
				return a
			}
		}
		t.Skip("sync.Pool did not return the same accumulator")
		return nil
	}

	a := get(10, nil) // sized for a 10-doc index
	a.gen = 1         // normalise: this pooled object may have been used by another test
	clear(a.stamp[:cap(a.stamp)])
	Put(a)

	a = get(10, a) // gen == 2
	if a.gen != 2 {
		t.Fatalf("setup: gen=%d", a.gen)
	}
	a.BeginRun()
	a.Add(7, 5.0) // stamp[7] = 2, Scores[7] = 5
	Put(a)

	a = get(3, a)          // a smaller index borrows the same accumulator
	a.gen = math.MaxUint32 // ... 2^32 queries later
	Put(a)

	a = get(3, a) // gen wraps: clear(a.stamp) clears stamp[:3] only, gen = 1
	if a.gen != 1 {
		t.Fatalf("setup: expected the wrap, gen=%d", a.gen)
	}
	Put(a)

	a = get(10, a) // the 10-doc index again: gen == 2 == the stale stamp[7]
	a.BeginRun()
	a.Add(7, 1.0)
	a.OrderTouched()
	if len(a.Touched) != 1 || a.Touched[0] != 7 || a.Scores[7] != 1.0 {
		t.Errorf("after a generation wrap at a smaller n: Add(7, 1.0) on a fresh Get(10) left Touched=%v Scores[7]=%v; want Touched=[7] Scores[7]=1",
			a.Touched, a.Scores[7])
	}
	Put(a)
}
