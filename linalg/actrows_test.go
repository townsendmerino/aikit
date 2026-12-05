package linalg

import (
	"math/rand/v2"
	"slices"
	"testing"
)

// The per-32 quantizer and the Q4_K group sums give the same bits split over any number of
// workers as on one goroutine, including a row count no width divides.
func TestQuantizeActGrouped_rowSplitBitIdentical(t *testing.T) {
	const M, K, g = 67, 3072, 32
	r := rand.New(rand.NewPCG(1, 2))
	a := make([]float32, M*K)
	for i := range a {
		a[i] = float32(r.NormFloat64()) * float32(1+i%7)
	}
	nG := K / g
	wantQ, wantS, wantSum := make([]int8, M*K), make([]float32, M*nG), make([]int32, M*nG)
	QuantizeActivationsGroupedInto(wantQ, wantS, a, M, K, g)
	for i := range wantSum { // independent of q4kActSumsRows
		for _, v := range wantQ[i*g : i*g+g] {
			wantSum[i] += int32(v)
		}
	}
	for _, width := range []int{1, 3, 8, 32} {
		ws := new(Workspace)
		ws.SetWorkers(width)
		aq, aS, n := quantizeActGrouped(ws, g, a, M, K)
		sums := make([]int32, M*nG)
		actRows(ws, M, K, func(m0, m1 int) { q4kActSumsRows(aq, sums, K, m0, m1) })
		if n != nG || !slices.Equal(aq, wantQ) || !slices.Equal(aS, wantS) || !slices.Equal(sums, wantSum) {
			t.Fatalf("width %d: the row split differs from the serial quantizer", width)
		}
	}
}

// actRows covers every row exactly once at every width.
func TestActRows_coversEveryRowOnce(t *testing.T) {
	for _, M := range []int{1, 2, 7, 67, 513} {
		for _, width := range []int{1, 3, 16} {
			ws := new(Workspace)
			ws.SetWorkers(width)
			seen := make([]int32, M)
			actRows(ws, M, 1<<16, func(m0, m1 int) {
				for m := m0; m < m1; m++ {
					seen[m]++ // spans are disjoint, so no two workers write one entry
				}
			})
			for m, c := range seen {
				if c != 1 {
					t.Fatalf("M %d, width %d: row %d visited %d times", M, width, m, c)
				}
			}
		}
	}
}
