package ann

import (
	"fmt"
	"math/rand/v2"
	"testing"
)

// dupCorpus is 2000 random unit vectors with 200 copies of one vector b
// interleaved (2200 vectors). It returns the corpus, b, and the ids of the copies.
func dupCorpus() (vecs [][]float32, b []float32, dupIDs []int) {
	rng := rand.New(rand.NewPCG(1, 2))
	base := randUnitSet(rng, 2000, 32)
	b = randUnit(rng, 32)
	for i, v := range base {
		vecs = append(vecs, v)
		if i%10 == 0 {
			dupIDs = append(dupIDs, len(vecs))
			vecs = append(vecs, b)
		}
	}
	return vecs, b, dupIDs
}

// layer0Unreachable counts the nodes no layer-0 path reaches from the entry
// point.
func layer0Unreachable(h *HNSW) int {
	seen := make([]bool, h.Len())
	stack := []int{h.entry}
	seen[h.entry] = true
	for len(stack) > 0 {
		d := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		for _, x := range h.nbrs(d, 0) {
			if !seen[x] {
				seen[x] = true
				stack = append(stack, int(x))
			}
		}
	}
	n := 0
	for _, s := range seen {
		if !s {
			n++
		}
	}
	return n
}

// TestHNSW_duplicateVectorsAreFound: a query for a vector with 200 exact copies
// in a 2200-vector index returns 50 of them at k = 50, as Flat does, in every
// build variant. With ties broken by id alone every copy after the first 2·M+1
// had no in-edge and the query stopped at 2·M+1.
func TestHNSW_duplicateVectorsAreFound(t *testing.T) {
	vecs, b, _ := dupCorpus()
	want := New(vecs).Query(b, 50)
	for _, cfg := range []Config{{Seed: 1}, {Seed: 1, SimpleNeighbors: true}, {Seed: 1, Int8: true}} {
		h := BuildHNSW(vecs, cfg)
		if got := h.QueryEf(b, 50, h.Len()); len(got) != len(want) {
			t.Errorf("cfg=%+v: QueryEf(dup, k=50, ef=Len=%d) returned %d hits, Flat returns %d", cfg, h.Len(), len(got), len(want))
		}
	}
}

// TestHNSW_duplicateVectorsFilter: QueryFilter restricted to the later 100 of
// the 200 copies finds them; they were unreachable, so it returned none.
func TestHNSW_duplicateVectorsFilter(t *testing.T) {
	vecs, b, dupIDs := dupCorpus()
	late := map[int]bool{}
	for _, id := range dupIDs[100:] {
		late[id] = true
	}
	keep := func(i int) bool { return late[i] }
	want := New(vecs).QueryFilter(b, 10, keep)
	h := BuildHNSW(vecs, Config{Seed: 1})
	if got := h.QueryFilter(b, 10, keep); len(got) != len(want) {
		t.Errorf("QueryFilter(dup, 10, keep=later 100 copies): HNSW returned %d hits, Flat returns %d", len(got), len(want))
	}
}

// TestHNSW_identicalCorpusIsReachable: in an index of nothing but copies of one
// vector, every node is reachable from the entry point at layer 0, for each
// neighbor selection, storage mode and M, and Query(v, 100) returns 100 hits.
// Every similarity in such a graph is an exact tie, so this is the case linkCmp's
// in-degree rule exists for.
func TestHNSW_identicalCorpusIsReachable(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	v := randUnit(rng, 32)
	same := make([][]float32, 500)
	for i := range same {
		same[i] = v
	}
	for _, m := range []int{2, 16} {
		for _, simple := range []bool{false, true} {
			for _, i8 := range []bool{false, true} {
				cfg := Config{M: m, Seed: 1, SimpleNeighbors: simple, Int8: i8}
				name := fmt.Sprintf("M=%d simple=%v int8=%v", m, simple, i8)
				h := BuildHNSW(same, cfg)
				if u := layer0Unreachable(h); u != 0 {
					t.Errorf("%s: %d of %d nodes unreachable from the entry point at layer 0", name, u, h.Len())
				}
				if got := h.Query(v, 100); len(got) != 100 {
					t.Errorf("%s: Query(v, 100) over 500 identical vectors returned %d hits, want 100", name, len(got))
				}
			}
		}
	}
}
