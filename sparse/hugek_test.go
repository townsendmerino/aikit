package sparse

import (
	"math"
	"runtime"
	"testing"
)

// TestQuery_hugeK: k far above the corpus size must cost O(corpus), not O(k),
// and k = math.MaxInt must not panic. The selector is pooled, so a k-sized
// buffer would also stay pinned in the pool.
func TestQuery_hugeK(t *testing.T) {
	docs := []SparseVec{{Terms: []uint32{1}, Weights: []float32{1}}, {Terms: []uint32{1, 2}, Weights: []float32{2, 1}}}
	ix := New(docs)
	q := SparseVec{Terms: []uint32{1}, Weights: []float32{1}}
	want := ix.Query(q, -1)
	const bigK = 4 << 20
	var m0, m1 runtime.MemStats
	runtime.ReadMemStats(&m0)
	got := ix.Query(q, bigK)
	runtime.ReadMemStats(&m1)
	if len(got) != len(want) {
		t.Errorf("Query(k=%d) = %v want %v", bigK, got, want)
	}
	if alloc := m1.TotalAlloc - m0.TotalAlloc; alloc > 1<<20 {
		t.Errorf("Query(q, k=%d) on a 2-document index allocated %d bytes (%.0f MiB)", bigK, alloc, float64(alloc)/(1<<20))
	}
	func() {
		defer func() {
			if r := recover(); r != nil {
				t.Errorf("Query(q, k=math.MaxInt) on a 2-document index panicked: %v", r)
			}
		}()
		_ = ix.Query(q, math.MaxInt)
	}()
}
