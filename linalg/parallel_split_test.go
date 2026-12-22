package linalg

import (
	"runtime"
	"sync"
	"testing"
)

// TestParallelSpawnCols_grainByPlatform: every column is handed out exactly once, in chunk/8 grains on Apple silicon and chunk/4
// grains elsewhere.
func TestParallelSpawnCols_grainByPlatform(t *testing.T) {
	const N, workers = 1024, 4 // chunk 256
	grain := 64
	if runtime.GOOS == "darwin" && runtime.GOARCH == "arm64" {
		grain = 32
	}
	var mu sync.Mutex
	seen, calls := make([]int, N), 0
	parallelSpawnCols(N, workers, func(j0, j1 int) {
		mu.Lock()
		defer mu.Unlock()
		calls++
		if j1-j0 != grain {
			t.Errorf("span [%d,%d) is %d columns, want %d", j0, j1, j1-j0, grain)
		}
		for j := j0; j < j1; j++ {
			seen[j]++
		}
	})
	if calls != N/grain {
		t.Errorf("%d spans, want %d", calls, N/grain)
	}
	for j, n := range seen {
		if n != 1 {
			t.Fatalf("column %d computed %d times, want once", j, n)
		}
	}
}
