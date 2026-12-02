package linalg

import (
	"runtime"
	"sync"
	"testing"
)

// TestParallelSpawnCols_grainsCoverWholeOutputLines asserts, through the fan-out itself, that its grains tile
// [0,N) exactly once and that on amd64 every grain starts on a 64-byte boundary of a float32 output row
// (16 columns), so no two workers write one output cache line. The shapes are projection widths of small
// models, where the fan-out's grain is at its smallest.
func TestParallelSpawnCols_grainsCoverWholeOutputLines(t *testing.T) {
	for _, N := range []int{2, 15, 128, 256, 896, 1536, 3072, 4864, 8960, 8961} {
		for _, workers := range []int{1, 2, 6, 12, 16, 32} {
			var mu sync.Mutex
			seen := make([]int, N)
			parallelSpawnCols(N, workers, func(j0, j1 int) {
				mu.Lock()
				defer mu.Unlock()
				if j0%8 != 0 {
					t.Errorf("N=%d workers=%d: a grain starts at column %d, splitting an 8-column group", N, workers, j0)
				}
				if runtime.GOARCH == "amd64" && j0%16 != 0 {
					t.Errorf("N=%d workers=%d: a grain starts at column %d, inside another worker's output line", N, workers, j0)
				}
				for j := j0; j < j1; j++ {
					seen[j]++
				}
			})
			for j, n := range seen {
				if n != 1 {
					t.Fatalf("N=%d workers=%d: column %d computed %d times", N, workers, j, n)
				}
			}
		}
	}
}
