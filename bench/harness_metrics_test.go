package bench

import (
	"math"
	"math/rand"
	"strings"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/townsendmerino/aikit/v2/ann"
)

func metricsCorpus(n, d int) ([][]float32, [][]float32) {
	rng := rand.New(rand.NewSource(1))
	unit := func() []float32 {
		v := make([]float32, d)
		var norm float64
		for j := range v {
			v[j] = float32(rng.NormFloat64())
			norm += float64(v[j]) * float64(v[j])
		}
		inv := float32(1 / math.Sqrt(norm))
		for j := range v {
			v[j] *= inv
		}
		return v
	}
	corpus := make([][]float32, n)
	for i := range corpus {
		corpus[i] = unit()
	}
	queries := make([][]float32, 16)
	for i := range queries {
		queries[i] = unit()
	}
	return corpus, queries
}

// TestHarness_reportsAllocsAndQPS gates perf-campaign item 1's harness half.
// Latency alone was not enough to see several campaign results: item 8 removed
// 12.7 MiB per call for no time change, item 4 cut allocation 99% for −5%, and
// item 16 found throughput plateauing at a memory-bandwidth ceiling that serial
// latency over-predicts. So the harness now reports allocation and CONCURRENT
// throughput too, and this checks those fields are populated rather than
// silently zero.
func TestHarness_reportsAllocsAndQPS(t *testing.T) {
	corpus, queries := metricsCorpus(2000, 64)
	results := Run(corpus, queries, 10, ann.Config{})
	if len(results) == 0 {
		t.Fatal("no results")
	}
	for _, r := range results {
		// TIMER-INDEPENDENT metrics — populated regardless of clock resolution, so
		// asserted on every platform.
		if r.Concurrency < 1 {
			t.Errorf("%s: Concurrency = %d, want >= 1", r.Name, r.Concurrency)
		}
		if r.BytesPerQuery <= 0 {
			t.Errorf("%s: BytesPerQuery = %v, want > 0 — every query allocates its hit slice",
				r.Name, r.BytesPerQuery)
		}
		if r.AllocsPerQuery <= 0 {
			t.Errorf("%s: AllocsPerQuery = %v, want > 0", r.Name, r.AllocsPerQuery)
		}
		// TIMER-DERIVED metrics — only assert where the monotonic clock resolved the
		// work (§1.37). QPS is a RATE: concurrentQPS returns 0 when its window
		// underflows the clock (elapsed<=0), so "QPS>0" flakes to a spurious failure
		// on the virtualized Windows CI runner. p50 rounding to 0.000 ms is the tell.
		// (Sibling of the degenerate-latency skip in TestHarness_warmupExcluded.)
		//
		// QPS is not compared with Mean here: the two are timed in separate windows,
		// so load that falls on one of them alone moves their ratio without bound.
		// TestConcurrentQPS_exactOnAFakeClock checks the arithmetic.
		if r.P50 > 0 && r.QPS <= 0 {
			t.Errorf("%s: QPS = %v, want > 0 — the concurrent pass did not run", r.Name, r.QPS)
		}
		t.Logf("%-7s p50=%.3fms QPS×%d=%.0f allocs/q=%.0f B/q=%.0f",
			r.Name, r.P50, r.Concurrency, r.QPS, r.AllocsPerQuery, r.BytesPerQuery)
	}
	if tbl := Table(results); !strings.Contains(tbl, "QPS") || !strings.Contains(tbl, "allocs/q") {
		t.Errorf("Table omits the new columns:\n%s", tbl)
	}
}

// TestConcurrentQPS_exactOnAFakeClock checks that QPS is the queries issued over the
// time they took, at the concurrency asked for, and is not a restatement of serial
// latency. Every query takes exactly 10 ms of synctest's fake clock, so the answer is
// exact and the machine's load cannot move it.
func TestConcurrentQPS_exactOnAFakeClock(t *testing.T) {
	const perQuery = 10 * time.Millisecond
	queries := make([][]float32, 8) // 4 passes: 32 queries
	for _, tc := range []struct {
		conc   int
		window time.Duration // ⌈32/conc⌉ rounds of perQuery
	}{{1, 320 * time.Millisecond}, {3, 110 * time.Millisecond}, {4, 80 * time.Millisecond}} {
		synctest.Test(t, func(t *testing.T) {
			var calls atomic.Int64
			query := func([]float32, int) []ann.Hit {
				calls.Add(1)
				time.Sleep(perQuery)
				return nil
			}
			got := concurrentQPS(query, queries, 10, tc.conc)
			if want := 32 / tc.window.Seconds(); got != want {
				t.Errorf("conc=%d: QPS = %v, want %v (32 queries in %v)", tc.conc, got, want, tc.window)
			}
			if n := calls.Load(); n != 32 {
				t.Errorf("conc=%d: %d queries ran, want 32", tc.conc, n)
			}
		})
	}
}

// TestHarness_warmupExcluded checks the warm-up runs before timing. Without it
// the first query's cold-start lands in the latency distribution, which shows up
// worst at p99.
func TestHarness_warmupExcluded(t *testing.T) {
	corpus, queries := metricsCorpus(1000, 64)
	results := Run(corpus, queries, 10, ann.Config{})
	for _, r := range results {
		if r.P50 <= 0 {
			// p50 rounds to 0: the platform's monotonic clock can't resolve
			// sub-millisecond work (GitHub's virtualized Windows runner ticks at
			// ~1ms). The ratio check below divides by p50, so it is meaningless once
			// p50 is unresolved — gate on the DENOMINATOR quantity, not on both being
			// zero (a coarse timer that gives p50=0, p99=1ms would otherwise fail it
			// spuriously). §1.37. The warm-up path is platform-independent and
			// covered on the higher-resolution runners, so skip.
			t.Skipf("%s: timer resolution too coarse to measure sub-ms queries "+
				"(p50=%v p99=%v); warm-up exclusion is covered on higher-res runners",
				r.Name, r.P50, r.P99)
		}
		// A cold first call is typically orders of magnitude slower than steady
		// state; with warm-up excluded the spread stays bounded.
		if r.P99 > r.P50*100 {
			t.Errorf("%s: p99 %.4fms is >100× p50 %.4fms — is the cold first query "+
				"still inside the measured loop?", r.Name, r.P99, r.P50)
		}
	}
}
