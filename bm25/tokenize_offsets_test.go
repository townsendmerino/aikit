package bm25

import (
	"math"
	"testing"
)

// TestLowerRef_offsetsPast2GiB: a token lowered into an arena already 2 GiB long
// must record its true offsets. The arena is staged directly (untouched zero
// pages) rather than built from gigabytes of text.
func TestLowerRef_offsetsPast2GiB(t *testing.T) {
	if testing.Short() {
		t.Skip("reserves 2 GiB of address space")
	}
	if math.MaxInt == math.MaxInt32 {
		t.Skip("needs a 64-bit int")
	}
	n := math.MaxInt32
	n++ // 2 GiB
	bufs := &tokBuffers{arena: make([]byte, n, n+64)}
	r := lowerRef("AB", bufs)
	if !r.arena {
		t.Fatal("setup: expected an arena-backed token")
	}
	if r.lo != n || r.hi != n+2 {
		t.Errorf("token lowered at arena offset %d..%d was recorded as tokRef{lo:%d, hi:%d}", n, n+2, r.lo, r.hi)
	}
}
