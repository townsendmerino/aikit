package bm25

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"runtime"
	"testing"
)

// randCorpus builds a small adversarial corpus: wildly varying lengths
// (empty docs, single-token docs, one very long doc), a tiny vocabulary so
// terms are common (df > N/2) and scores tie constantly.
func randCorpus(rng *rand.Rand) ([][]string, []string) {
	nv := 1 + rng.IntN(10)
	vocab := make([]string, nv)
	for i := range vocab {
		vocab[i] = fmt.Sprintf("t%d", i)
	}
	n := rng.IntN(45)
	docs := make([][]string, n)
	longAt := -1
	if n > 0 && rng.IntN(3) == 0 {
		longAt = rng.IntN(n)
	}
	for d := range docs {
		var l int
		switch rng.IntN(6) {
		case 0:
			l = 0
		case 1:
			l = 1
		case 2:
			l = 2
		default:
			l = rng.IntN(12)
		}
		if d == longAt {
			l = 500 + rng.IntN(3000)
		}
		doc := make([]string, l)
		// skewed term choice: some docs are one term repeated
		mono := rng.IntN(4) == 0
		m := vocab[rng.IntN(nv)]
		for i := range doc {
			if mono {
				doc[i] = m
			} else {
				doc[i] = vocab[rng.IntN(nv)]
			}
		}
		docs[d] = doc
	}
	return docs, vocab
}

func randQuery(rng *rand.Rand, vocab []string) []string {
	ql := rng.IntN(12)
	q := make([]string, ql)
	for i := range q {
		switch rng.IntN(8) {
		case 0:
			q[i] = "absent"
		case 1:
			if i > 0 {
				q[i] = q[rng.IntN(i)] // repeated query term
				continue
			}
			fallthrough
		default:
			q[i] = vocab[rng.IntN(len(vocab))]
		}
	}
	return q
}

func sameResults(a, b []Result) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i].Doc != b[i].Doc || math.Float64bits(a[i].Score) != math.Float64bits(b[i].Score) {
			return false
		}
	}
	return true
}

// TestTopK_hugeK: k larger than the corpus is a legal request ("the k
// highest-scoring documents"); the work and memory must be bounded by the
// corpus, not by k.
func TestTopK_hugeK(t *testing.T) {
	ix := Build([][]string{{"a", "b"}, {"a"}, {"c"}})
	want := ix.TopK([]string{"a"}, -1)

	// Memory follows the corpus, not k: a 3-document index, k = 4M.
	const bigK = 4 << 20
	var m0, m1 runtime.MemStats
	runtime.ReadMemStats(&m0)
	got := ix.TopK([]string{"a"}, bigK)
	runtime.ReadMemStats(&m1)
	if !sameResults(got, want) {
		t.Errorf("TopK(k=%d) = %v, want %v", bigK, got, want)
	}
	if alloc := m1.TotalAlloc - m0.TotalAlloc; alloc > 1<<20 {
		t.Errorf("TopK(q, k=%d) on a 3-document index allocated %d bytes (%.0f MiB): O(k), not O(corpus)", bigK, alloc, float64(alloc)/(1<<20))
	}

	// k = math.MaxInt ("give me everything") must not panic.
	func() {
		defer func() {
			if r := recover(); r != nil {
				t.Errorf("TopK(q, k=math.MaxInt) on a 3-document index panicked: %v", r)
			}
		}()
		if got := ix.TopK([]string{"a"}, math.MaxInt); !sameResults(got, want) {
			t.Errorf("TopK(k=MaxInt) = %v, want %v", got, want)
		}
	}()
	// The same through the filter entry point.
	func() {
		defer func() {
			if r := recover(); r != nil {
				t.Errorf("TopKFilter(q, k=math.MaxInt, allow) panicked: %v", r)
			}
		}()
		_ = ix.TopKFilter([]string{"a"}, math.MaxInt, func(int) bool { return true })
	}()
}

// TestReadIndex_everyByteMutation: every single-byte mutation of a small saved
// index either fails to load with ErrFormat or loads into an index whose
// queries neither panic nor disagree with the exhaustive scorer.
func TestReadIndex_everyByteMutation(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 7))
	docs, vocab := randCorpus(rng)
	for len(docs) < 8 {
		docs, vocab = randCorpus(rng)
	}
	var buf bytes.Buffer
	if _, err := Build(docs).WriteTo(&buf); err != nil {
		t.Fatal(err)
	}
	blob := buf.Bytes()
	queries := make([][]string, 20)
	for i := range queries {
		queries[i] = randQuery(rng, vocab)
	}
	loaded, rejected := 0, 0
	for pos := 0; pos < len(blob); pos++ {
		for _, delta := range []byte{1, 0x80, 0xff} {
			m := bytes.Clone(blob)
			m[pos] ^= delta
			ix, err := ReadIndex(bytes.NewReader(m))
			if err != nil {
				if !errors.Is(err, ErrFormat) {
					t.Fatalf("pos %d: error does not wrap ErrFormat: %v", pos, err)
				}
				rejected++
				continue
			}
			loaded++
			for _, q := range queries {
				for _, k := range []int{-1, 0, 1, 3, len(docs) + 2} {
					got := ix.TopK(q, k)
					want := ix.topKExhaustive(q, k)
					if !sameResults(got, want) {
						t.Fatalf("pos %d ^%#x: loaded index TopK != exhaustive (K1=%v B=%v) q=%v k=%d\n got=%v\n want=%v", pos, delta, ix.K1, ix.B, q, k, got, want)
					}
				}
				_ = ix.Scores(q)
			}
			var out bytes.Buffer
			if _, err := ix.WriteTo(&out); err != nil {
				t.Fatalf("pos %d: re-save of a loaded index failed: %v", pos, err)
			}
			// (flags, pad and the docLen padding are ignored on load, so the bytes
			// need not match; the re-saved index must load and answer identically.)
			ix3, err := ReadIndex(bytes.NewReader(out.Bytes()))
			if err != nil {
				t.Fatalf("pos %d ^%#x: re-saved index does not load: %v", pos, delta, err)
			}
			for _, q := range queries {
				if a, b := ix.TopK(q, -1), ix3.TopK(q, -1); !sameResults(a, b) {
					t.Fatalf("pos %d ^%#x: re-saved index answers differently: %v vs %v", pos, delta, a, b)
				}
			}
		}
	}
	// truncations
	for n := 0; n < len(blob); n++ {
		if _, err := ReadIndex(bytes.NewReader(blob[:n])); err == nil {
			t.Fatalf("truncation to %d of %d bytes loaded", n, len(blob))
		}
	}
	t.Logf("%d mutated blobs loaded (and queried), %d rejected", loaded, rejected)
}
