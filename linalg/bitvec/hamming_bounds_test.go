package bitvec

import (
	"fmt"
	"math/bits"
	"math/rand/v2"
	"testing"
)

// hammingDef is HammingRows' documented definition: dst[i] = popcount(q[:words] ^ codes[i*words:(i+1)*words]).
func hammingDef(q, codes []uint64, words, n int) []uint16 {
	out := make([]uint16, n)
	for i := range n {
		s := 0
		for j := range words {
			s += bits.OnesCount64(q[j] ^ codes[i*words+j])
		}
		out[i] = uint16(s)
	}
	return out
}

// TestHammingRows_longQuery: a q longer than words (a reused scratch buffer) reads only q[:words], through the dispatched
// kernel and through hammingRowsGeneric, whose default loop is the path every word count but 4 and 12 takes off amd64.
func TestHammingRows_longQuery(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	for _, words := range []int{1, 2, 4, 5, 8, 12, 16} {
		const n = 6
		q := make([]uint64, words+3)
		for i := range q {
			q[i] = r.Uint64()
		}
		codes := make([]uint64, n*words)
		for i := range codes {
			codes[i] = r.Uint64()
		}
		want := hammingDef(q, codes, words, n)
		for name, fn := range map[string]func(q, codes []uint64, words, n int, dst []uint16){
			"HammingRows":        HammingRows,
			"hammingRowsGeneric": hammingRowsGeneric,
		} {
			got := make([]uint16, n)
			fn(q, codes, words, n, got)
			for i := range n {
				if got[i] != want[i] {
					t.Errorf("%s words=%d len(q)=%d: dst = %v, want %v", name, words, len(q), got, want)
					break
				}
			}
		}
	}
}

// TestHammingRows_shortBuffersPanic: a q, codes or dst shorter than the shape, or a negative dim, panics before any kernel
// runs. The assembly kernels trust the lengths, so without the check a short codes or dst is read or written past its end.
func TestHammingRows_shortBuffersPanic(t *testing.T) {
	for _, words := range []int{4, 12, 5} {
		const n = 8
		cases := []struct {
			name     string
			q, codes []uint64
			words, n int
			dst      []uint16
		}{
			{"short dst", make([]uint64, words), make([]uint64, n*words), words, n, make([]uint16, n-1)},
			{"short codes", make([]uint64, words), make([]uint64, (n-1)*words), words, n, make([]uint16, n)},
			{"short q", make([]uint64, words-1), make([]uint64, n*words), words, n, make([]uint16, n)},
			{"negative n", make([]uint64, words), make([]uint64, n*words), words, -1, make([]uint16, n)},
			{"negative words", make([]uint64, words), make([]uint64, n*words), -1, n, make([]uint16, n)},
		}
		for _, c := range cases {
			panicked := func() (p any) {
				defer func() { p = recover() }()
				HammingRows(c.q, c.codes, c.words, c.n, c.dst)
				return nil
			}()
			if panicked == nil {
				t.Errorf("words=%d %s: HammingRows returned normally, want a panic", words, c.name)
			} else if s := fmt.Sprint(panicked); s[:7] != "linalg:" {
				t.Errorf("words=%d %s: panic %q lacks the linalg: prefix", words, c.name, s)
			}
		}
	}
}
