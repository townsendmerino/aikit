//go:build amd64

package linalg

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
)

type w4a8TileCase struct {
	aq             []int8
	aScales        []float32
	w4             []byte
	wScales        []float32
	M, K, N        int
	nGroups, bpr   int
	panelBytesList []int
}

func newW4A8TileCase(r *rand.Rand, M, K, N int) w4a8TileCase {
	nGroups, bpr := groupsFor(K, 32)
	c := w4a8TileCase{M: M, K: K, N: N, nGroups: nGroups, bpr: bpr,
		panelBytesList: []int{w4a8TilePanelBytes, 4 * K, 12 * K}}
	c.aq = make([]int8, M*K)
	for i := range c.aq {
		c.aq[i] = int8(r.IntN(256) - 128)
	}
	c.aScales = make([]float32, M)
	for i := range c.aScales {
		c.aScales[i] = float32(r.Float64()) * 0.02
	}
	c.aScales[M/2] = 0
	c.w4 = make([]byte, N*bpr)
	for i := range c.w4 {
		c.w4[i] = byte(r.IntN(256))
	}
	c.wScales = make([]float32, N*nGroups)
	for i := range c.wScales {
		c.wScales[i] = float32(r.NormFloat64()) * 0.01
	}
	return c
}

// run fills dst the way w4a8Span does (a panel driver over the leading rows, then w4a8SpanRows over the rest),
// over column spans split across workers, and returns the rows the driver took in the first span.
func (c w4a8TileCase) run(dst []float32, workers, panelBytes int, ref bool) int {
	took := -1
	span := func(j0, j1 int) {
		var n int
		if ref {
			n = w4a8TileRowsPanelRef(c.aq, c.aScales, c.w4, c.wScales, dst, c.M, c.K, c.N, 32, c.nGroups, c.bpr, j0, j1, panelBytes)
		} else {
			n = w4a8TileRowsPanel(c.aq, c.aScales, c.w4, c.wScales, dst, c.M, c.K, c.N, 32, c.nGroups, c.bpr, j0, j1, panelBytes)
		}
		if j0 == 0 {
			took = n
		}
		w4a8SpanRows(c.aq, c.aScales, c.w4, c.wScales, dst, c.K, c.N, 32, c.nGroups, c.bpr, n, c.M, j0, j1)
	}
	if workers <= 1 {
		span(0, c.N)
	} else {
		parallelSpawnCols(c.N, workers, span)
	}
	return took
}

func nanFilled(n int) []float32 {
	d := make([]float32, n)
	for i := range d {
		d[i] = float32(math.NaN())
	}
	return d
}

// TestW4A8TileRowsPanel_bitIdenticalToRefEveryM asserts the 8+4-row driver, with the one-row tail, equals the
// replaced 4-row driver with the same tail, bit for bit, at every M from 1 to 48 (every M%8 tail and M < 4),
// on full and ragged K, at 1, 3 and 16 workers and three panel sizes, and that both take the same rows.
func TestW4A8TileRowsPanel_bitIdenticalToRefEveryM(t *testing.T) {
	if !cpufeat.HasAVX2 || cpufeat.HasAVX512VNNIVL {
		t.Skip("the AVX2 tile does not run on this host")
	}
	r := rand.New(rand.NewPCG(17, 19))
	for _, K := range []int{32, 96 + 5, 1536, 4864 + 17, 8960} {
		for M := 1; M <= 48; M++ {
			c := newW4A8TileCase(r, M, K, 133)
			for _, workers := range []int{1, 3, 16} {
				for _, pb := range c.panelBytesList {
					want, got := nanFilled(M*c.N), nanFilled(M*c.N)
					nw := c.run(want, workers, pb, true)
					ng := c.run(got, workers, pb, false)
					if ng != nw {
						t.Fatalf("K=%d M=%d w=%d panel %d B: took %d rows, the replaced driver %d", K, M, workers, pb, ng, nw)
					}
					for i := range got {
						if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
							t.Fatalf("K=%d M=%d w=%d panel %d B: dst[%d,%d] = %v, the replaced driver %v", K, M, workers, pb, i/c.N, i%c.N, got[i], want[i])
						}
					}
				}
			}
		}
	}
}

// TestW4A8Row4TileRowsPanel_bitIdenticalToRefEveryM is the same comparison for the LayoutRow4 driver, on the
// rows it covers (M&^3; the rest are its caller's), over quad spans split across workers.
func TestW4A8Row4TileRowsPanel_bitIdenticalToRefEveryM(t *testing.T) {
	if !row4Usable() {
		t.Skip("the amd64 row4 layout does not run on this host")
	}
	r := rand.New(rand.NewPCG(23, 29))
	const N = 132
	for _, K := range []int{32, 1536, 8960} {
		c := newW4A8TileCase(r, 48, K, N)
		s16 := make([]uint16, len(c.wScales))
		F32ToF16Slice(s16, c.wScales)
		w4r4 := RepackW4A8Row4(c.w4, N, K, 32)
		s4 := RepackW4A8Row4ScalesF16(s16, N, K, 32)
		for M := 1; M <= 48; M++ {
			for _, workers := range []int{1, 3, 16} {
				for _, pb := range c.panelBytesList {
					run := func(dst []float32, ref bool) int {
						took := -1
						span := func(q0, q1 int) {
							var n int
							if ref {
								n = w4a8Row4TileRowsPanelRef(c.aq, c.aScales, w4r4, s4, dst, M, K, N, c.nGroups, c.bpr, q0, q1, pb)
							} else {
								n = w4a8Row4TileRowsPanel(c.aq, c.aScales, w4r4, s4, dst, M, K, N, c.nGroups, c.bpr, q0, q1, pb)
							}
							if q0 == 0 {
								took = n
							}
						}
						if workers <= 1 {
							span(0, N/4)
						} else {
							parallelSpawnCols(N/4, workers, span)
						}
						return took
					}
					want, got := nanFilled(M*N), nanFilled(M*N)
					nw, ng := run(want, true), run(got, false)
					if ng != nw {
						t.Fatalf("K=%d M=%d w=%d panel %d B: took %d rows, the replaced driver %d", K, M, workers, pb, ng, nw)
					}
					for i := range got {
						if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
							t.Fatalf("K=%d M=%d w=%d panel %d B: dst[%d,%d] = %v, the replaced driver %v", K, M, workers, pb, i/N, i%N, got[i], want[i])
						}
					}
				}
			}
		}
	}
}

// TestW4A8TileRowsPanel_allocsNotAboveRef asserts one call of the 8+4-row driver allocates no more than one
// call of the replaced driver, at shapes with and without a 4-row tail and with several panels.
func TestW4A8TileRowsPanel_allocsNotAboveRef(t *testing.T) {
	if !cpufeat.HasAVX2 || cpufeat.HasAVX512VNNIVL {
		t.Skip("the AVX2 tile does not run on this host")
	}
	r := rand.New(rand.NewPCG(31, 37))
	for _, sh := range [][2]int{{36, 1536}, {48, 8960}, {44, 4864 + 17}} {
		c := newW4A8TileCase(r, sh[0], sh[1], 64)
		dst := make([]float32, c.M*c.N)
		call := func(ref bool) func() {
			return func() {
				if ref {
					w4a8TileRowsPanelRef(c.aq, c.aScales, c.w4, c.wScales, dst, c.M, c.K, c.N, 32, c.nGroups, c.bpr, 0, c.N, w4a8TilePanelBytes)
				} else {
					w4a8TileRowsPanel(c.aq, c.aScales, c.w4, c.wScales, dst, c.M, c.K, c.N, 32, c.nGroups, c.bpr, 0, c.N, w4a8TilePanelBytes)
				}
			}
		}
		call(true)()
		call(false)()
		old, cur := testing.AllocsPerRun(50, call(true)), testing.AllocsPerRun(50, call(false))
		t.Logf("M=%d K=%d: allocs per call %.2f, replaced driver %.2f", c.M, c.K, cur, old)
		if cur > old {
			t.Fatalf("M=%d K=%d: %.2f allocs per call, the replaced driver %.2f", c.M, c.K, cur, old)
		}
	}
}
