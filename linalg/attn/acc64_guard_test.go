package attn

import (
	"fmt"
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/aikit/v2/internal/guardmem"
)

// TestAcc64Entries_guardedExactMinimum: the exported acc64 entries with the key / value cache sized to exactly the documented minimum
// (off + (n-1)*stride + width, so the LAST row is shorter than the stride) and every slice against a guard page.
func TestAcc64Entries_guardedExactMinimum(t *testing.T) {
	if !guardmem.Supported {
		t.Skip("no guard pages here")
	}
	r := rand.New(rand.NewPCG(71, 72))
	run := func(a *guardmem.Arena, name string, fn func()) {
		t.Helper()
		if f := a.Run(name, fn); f != nil {
			t.FailNow() // Run has reported the fault; one is enough
		}
	}
	for _, atEnd := range []bool{true, false} {
		f32 := func(a *guardmem.Arena, name string, n int) []float32 {
			s := make([]float32, n)
			for i := range s {
				s[i] = float32(r.NormFloat64())
			}
			if atEnd {
				return guardmem.EndCopy(a, name, s)
			}
			return guardmem.StartCopy(a, name, s)
		}
		u16 := func(a *guardmem.Arena, name string, n int) []uint16 {
			s := make([]uint16, n)
			for i := range s {
				s[i] = uint16(r.IntN(0x7c00))
			}
			if atEnd {
				return guardmem.EndCopy(a, name, s)
			}
			return guardmem.StartCopy(a, name, s)
		}
		for _, K := range []int{1, 3, 4, 8, 12, 16, 31, 32, 33, 64} {
			for _, N := range []int{1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 48} {
				for _, pad := range []int{0, 1, 4, 1024 - K} {
					for _, G := range []int{1, 2, 6} {
						a := guardmem.New(t)
						stride, off := K+pad, pad/2
						need := off + (N-1)*stride + K
						q := f32(a, "q", G*K)
						keys := f32(a, "keys", need)
						keysH := u16(a, "keys16", need)
						dst := f32(a, "dst", G*N)
						nm := fmt.Sprintf("G=%d K=%d N=%d stride=%d off=%d", G, K, N, stride, off)
						run(a, "MatmulQKAcc64 "+nm, func() { MatmulQKAcc64(q, keys, dst, G, K, N, off, stride) })
						run(a, "MatmulQKAcc64F16 "+nm, func() { MatmulQKAcc64F16(q, keysH, dst, G, K, N, off, stride) })
						run(a, "MatmulQKAcc64Group "+nm, func() { MatmulQKAcc64Group(q, keys, dst, G, K, N, off, stride) })

						// the same shape read as scores[G, nKeys=N] . V[nKeys, hd=K]
						scores := f32(a, "scores", G*N)
						out := f32(a, "out", G*K)
						acc := make([]float64, G*K)
						run(a, "MatmulAVAcc64 "+nm, func() { MatmulAVAcc64(scores, keys, out, acc, G, N, K, off, stride) })
						run(a, "MatmulAVAcc64F16 "+nm, func() { MatmulAVAcc64F16(scores, keysH, out, acc, G, N, K, off, stride) })
						run(a, "MatmulAVAcc64Group "+nm, func() { MatmulAVAcc64Group(scores, keys, out, acc, G, N, K, off, stride) })
					}
				}
			}
		}
		for n := 0; n <= 41; n++ {
			a := guardmem.New(t)
			row := f32(a, "row", n)
			run(a, fmt.Sprintf("SoftmaxExpAcc64 n=%d", n), func() { _ = SoftmaxExpAcc64(row, 0.5) })
		}
	}
}
