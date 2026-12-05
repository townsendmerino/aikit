package late

import (
	"math"
	"math/rand/v2"
	"testing"
)

// randMat returns rows random dim-wide vectors, unit-normalized when normalize is set.
func randMat(rng *rand.Rand, rows, dim int, normalize bool) [][]float32 {
	m := make([][]float32, rows)
	for i := range m {
		v := make([]float32, dim)
		var n float64
		for k := range v {
			v[k] = float32(rng.NormFloat64())
			n += float64(v[k]) * float64(v[k])
		}
		if normalize && n > 0 {
			for k := range v {
				v[k] = float32(float64(v[k]) / math.Sqrt(n))
			}
		}
		m[i] = v
	}
	return m
}

// TestIndex_QueryMatchesMaxSim: over random corpora, ScoreBatch equals MaxSim at
// every concurrency, and Query returns min(k, N) hits, best first, with no
// unreturned document beating the last one — including k above N.
func TestIndex_QueryMatchesMaxSim(t *testing.T) {
	for seed := uint64(0); seed < 300; seed++ {
		rng := rand.New(rand.NewPCG(seed, 0x1a7f))
		dim := 1 + rng.IntN(40)
		docs := make([][][]float32, rng.IntN(40))
		for i := range docs {
			docs[i] = randMat(rng, rng.IntN(20), dim, true)
		}
		q := randMat(rng, rng.IntN(6), dim, true)
		want := make([]float64, len(docs))
		for i := range docs {
			want[i] = MaxSim(q, docs[i])
		}
		for _, conc := range []int{0, 1, 5} {
			got := ScoreBatch(q, docs, conc)
			if len(got) != len(docs) {
				t.Fatalf("ScoreBatch len")
			}
			for i := range got {
				if got[i] != want[i] {
					t.Fatalf("seed %d: ScoreBatch[%d]=%v MaxSim=%v", seed, i, got[i], want[i])
				}
			}
		}
		ix := New(docs)
		for _, k := range []int{1, 3, len(docs), len(docs) + 4} {
			hits := ix.Query(q, k)
			if len(hits) != min(k, len(docs)) {
				t.Fatalf("seed %d: Query(k=%d) returned %d of %d docs", seed, k, len(hits), len(docs))
			}
			in := map[int]bool{}
			for i, h := range hits {
				if h.Score != want[h.Index] {
					t.Fatalf("seed %d: hit %v vs %v", seed, h, want[h.Index])
				}
				if i > 0 && hits[i-1].Score < h.Score {
					t.Fatalf("seed %d: not descending %v", seed, hits)
				}
				in[h.Index] = true
			}
			if len(hits) > 0 {
				last := hits[len(hits)-1].Score
				for i, s := range want {
					if !in[i] && s > last {
						t.Fatalf("seed %d: doc %d (%v) beats retained %v", seed, i, s, last)
					}
				}
			}
		}
	}
}

// TestIndex_QueryHugeK: k is an upper bound — k = math.MaxInt returns every
// document rather than panicking.
func TestIndex_QueryHugeK(t *testing.T) {
	ix := New([][][]float32{{{1, 0}}, {{0, 1}}})
	defer func() {
		if r := recover(); r != nil {
			t.Errorf("Query(q, k=math.MaxInt) on a 2-document index panicked: %v", r)
		}
	}()
	if hits := ix.Query([][]float32{{1, 0}}, math.MaxInt); len(hits) != 2 {
		t.Errorf("hits = %v", hits)
	}
}
