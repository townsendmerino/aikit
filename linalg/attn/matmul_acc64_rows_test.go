package attn

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/aikit/v2/internal/half"
)

// rowsCase is one shape of the multi-row checks: M query rows (or grouped heads) over n keys of a hd-wide head.
type rowsCase struct{ m, n, hd, off, stride int }

// rowsCases crosses the row counts either side of the 4- and 2-row kernels and the 8-row value batch with key counts either side of
// the 8-key block, the 16-key block and the 64-key chunk, and widths either side of every block, strip and buffer size, at strides
// that include a 4 KiB multiple for f32 (1024) and for halves (2048).
func rowsCases() []rowsCase {
	var cs []rowsCase
	for _, m := range []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 32} {
		for _, n := range []int{0, 1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 130} {
			for _, hd := range []int{4, 8, 12, 16, 24, 64, 72, 90, 128} {
				cs = append(cs, rowsCase{m, n, hd, hd, 2*hd + 3})
			}
		}
		for _, st := range []int{1024, 2048} {
			cs = append(cs, rowsCase{m, 40, 64, 64, st})
		}
		cs = append(cs, rowsCase{m, 20, 256, 0, 256}, rowsCase{m, 20, 260, 4, 270})
	}
	return cs
}

func widenHalves(h []uint16) []float32 {
	f := make([]float32, len(h))
	for i := range h {
		f[i] = half.ToF32(h[i])
	}
	return f
}

// rowsHalves returns n finite binary16 values and the same values widened to f32.
func rowsHalves(rng *rand.Rand, n int) (h []uint16, f []float32) {
	h = make([]uint16, n)
	for i := range h {
		h[i] = uint16(rng.Uint32())&0x83ff | uint16(8+rng.IntN(14))<<10
	}
	return h, widenHalves(h)
}

// cancelling makes the order of the additions visible in the f32 result. Random pairs of dims, and of keys, get equal cached values
// and huge opposite weights: each pair cancels exactly, but while it is open the running sum drops the low bits of whatever is added,
// so a sum taken in another order ends elsewhere. On plain random data the narrowing to f32 hides every such difference.
func cancelling(rng *rand.Rand, c rowsCase, h []uint16, q, scores []float32) {
	pairs := func(n int, rows int, w []float32, copyTo func(from, to int)) {
		p := rng.Perm(n)
		for i := 0; i+1 < n/2; i += 2 {
			copyTo(p[i], p[i+1])
			for r := range rows {
				x := float32(math.Ldexp(1+rng.Float64(), 36+rng.IntN(8)))
				w[r*n+p[i]], w[r*n+p[i+1]] = x, -x
			}
		}
	}
	pairs(c.hd, c.m, q, func(from, to int) {
		for j := range c.n {
			h[c.off+j*c.stride+to] = h[c.off+j*c.stride+from]
		}
	})
	pairs(c.n, c.m, scores, func(from, to int) {
		copy(h[c.off+to*c.stride:][:c.hd], h[c.off+from*c.stride:][:c.hd])
	})
}

// rowsReference is the definition both kernels are held to: one f64 sum per output in ascending order, narrowed once.
func rowsReference(m, n, hd, off, stride int, q, kv, scores []float32) (qk, av []float32) {
	qk, av = make([]float32, m*n), make([]float32, m*hd)
	for i := range m {
		for j := range n {
			var s float64
			for d := range hd {
				s += float64(q[i*hd+d]) * float64(kv[off+j*stride+d])
			}
			qk[i*n+j] = float32(s)
		}
		for d := range hd {
			var s float64
			for j := range n {
				s += float64(scores[i*n+j]) * float64(kv[off+j*stride+d])
			}
			av[i*hd+d] = float32(s)
		}
	}
	return qk, av
}

// TestAcc64Rows_matchReference holds every multi-row entry point, f32 and binary16, to the ascending f64 sums of rowsReference: the
// M-row calls a batched prefill makes and the grouped calls a decode step makes.
func TestAcc64Rows_matchReference(t *testing.T) {
	rng := rand.New(rand.NewPCG(41, 43))
	for _, c := range rowsCases() {
		span := c.off + max(0, c.n-1)*c.stride + c.hd
		h, _ := rowsHalves(rng, span)
		q, scores := randVec(rng, c.m*c.hd), randVec(rng, c.m*c.n)
		cancelling(rng, c, h, q, scores)
		kv := widenHalves(h)
		wantQK, wantAV := rowsReference(c.m, c.n, c.hd, c.off, c.stride, q, kv, scores)
		acc := make([]float64, c.m*c.hd)
		for _, e := range []struct {
			name string
			want []float32
			run  func(dst []float32)
		}{
			{"MatmulQKAcc64", wantQK, func(d []float32) { MatmulQKAcc64(q, kv, d, c.m, c.hd, c.n, c.off, c.stride) }},
			{"MatmulQKAcc64F16", wantQK, func(d []float32) { MatmulQKAcc64F16(q, h, d, c.m, c.hd, c.n, c.off, c.stride) }},
			{"MatmulQKAcc64Group", wantQK, func(d []float32) { MatmulQKAcc64Group(q, kv, d, c.m, c.hd, c.n, c.off, c.stride) }},
			{"MatmulQKAcc64GroupF16", wantQK, func(d []float32) { MatmulQKAcc64GroupF16(q, h, d, c.m, c.hd, c.n, c.off, c.stride) }},
			{"MatmulAVAcc64", wantAV, func(d []float32) { MatmulAVAcc64(scores, kv, d, acc[:c.hd], c.m, c.n, c.hd, c.off, c.stride) }},
			{"MatmulAVAcc64F16", wantAV, func(d []float32) { MatmulAVAcc64F16(scores, h, d, acc[:c.hd], c.m, c.n, c.hd, c.off, c.stride) }},
			{"MatmulAVAcc64Group", wantAV, func(d []float32) { MatmulAVAcc64Group(scores, kv, d, acc, c.m, c.n, c.hd, c.off, c.stride) }},
			{"MatmulAVAcc64GroupF16", wantAV, func(d []float32) { MatmulAVAcc64GroupF16(scores, h, d, acc, c.m, c.n, c.hd, c.off, c.stride) }},
		} {
			got := make([]float32, len(e.want))
			for i := range got {
				got[i] = float32(math.NaN())
			}
			e.run(got)
			if i := firstBitDiff(got, e.want); i >= 0 {
				t.Fatalf("%s %+v: output %d is %v (%08x), want %v (%08x)", e.name, c, i,
					got[i], math.Float32bits(got[i]), e.want[i], math.Float32bits(e.want[i]))
			}
		}
	}
}

// TestAcc64_neverAllocates: decode calls these thousands of times a token and prefill once a tile, so none may touch the heap,
// at any group size and whether or not the shape leaves a tail.
func TestAcc64_neverAllocates(t *testing.T) {
	const off = 8
	for _, m := range []int{1, 2, 4, 6, 7, 8, 32} {
		for _, n := range []int{64, 61} {
			for _, hd := range []int{128, 256} {
				stride := 2*hd + 16
				h, kv := rowsHalves(rand.New(rand.NewPCG(3, 5)), off+n*stride)
				q, scores, acc := make([]float32, m*hd), make([]float32, m*n), make([]float64, m*hd)
				ctx := make([]float32, m*hd)
				for name, run := range map[string]func(){
					"MatmulQKAcc64":         func() { MatmulQKAcc64(q, kv, scores, m, hd, n, off, stride) },
					"MatmulQKAcc64F16":      func() { MatmulQKAcc64F16(q, h, scores, m, hd, n, off, stride) },
					"MatmulQKAcc64Group":    func() { MatmulQKAcc64Group(q, kv, scores, m, hd, n, off, stride) },
					"MatmulQKAcc64GroupF16": func() { MatmulQKAcc64GroupF16(q, h, scores, m, hd, n, off, stride) },
					"MatmulAVAcc64":         func() { MatmulAVAcc64(scores, kv, ctx, acc, m, n, hd, off, stride) },
					"MatmulAVAcc64F16":      func() { MatmulAVAcc64F16(scores, h, ctx, acc, m, n, hd, off, stride) },
					"MatmulAVAcc64Group":    func() { MatmulAVAcc64Group(scores, kv, ctx, acc, m, n, hd, off, stride) },
					"MatmulAVAcc64GroupF16": func() { MatmulAVAcc64GroupF16(scores, h, ctx, acc, m, n, hd, off, stride) },
				} {
					t.Run(fmt.Sprintf("%s/m%d_n%d_hd%d", name, m, n, hd), func(t *testing.T) {
						if a := testing.AllocsPerRun(20, run); a != 0 {
							t.Errorf("%v allocations a call, want 0", a)
						}
					})
				}
			}
		}
	}
}
