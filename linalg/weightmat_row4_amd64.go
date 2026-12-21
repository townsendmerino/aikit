//go:build amd64

package linalg

import (
	"fmt"
	"sync"

	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
	"github.com/townsendmerino/aikit/v2/linalg/internal/shape"
)

// row4Usable reports whether this amd64 CPU can safely dispatch the split-half +
// 4-row-interleaved W4A8 kernel: AVX2 + F16C without AVX-512 VNNI+VL (matching
// splitHalfUsable and w4a8TileRows so M=1 and M>1 stay bit-identical to the
// canonical AVX2 fold kernel).
func row4Usable() bool {
	return cpufeat.HasAVX2 && cpufeat.HasF16C && !cpufeat.HasAVX512VNNIVL
}

// RepackInt4Row4 populates w's optional split-half + 4-row-interleaved layout
// from its canonical int4 storage. Returns false, leaving w unchanged, when w
// is not int4-resident, row4Usable() is false, group != 32, rows%4 != 0, or
// cols%group != 0.
func (w *WeightMat) RepackInt4Row4() bool {
	if w.q4 == nil || !row4Usable() {
		return false
	}
	if w.group != 32 || w.rows%4 != 0 || w.cols%w.group != 0 || w.cols == 0 {
		return false
	}
	w.q4Row4 = RepackW4A8Row4(w.q4, w.rows, w.cols, w.group)
	w.q4Row4Scales16 = RepackW4A8Row4ScalesF16(w.q4s16, w.rows, w.cols, w.group)
	return true
}

// RepackW4A8Row4 converts canonical group-int4 packed weights into LayoutRow4.
func RepackW4A8Row4(packed []byte, N, K, group int) []byte {
	if group != 32 {
		panic(fmt.Sprintf("linalg: RepackW4A8Row4 requires group=32, got %d", group))
	}
	if N%4 != 0 {
		panic(fmt.Sprintf("linalg: RepackW4A8Row4 requires N a multiple of 4, got %d", N))
	}
	if K%group != 0 {
		panic(fmt.Sprintf("linalg: RepackW4A8Row4 requires K a multiple of group=%d, got %d", group, K))
	}
	_, bpr := groupsFor(K, group)
	if len(packed) < N*bpr {
		panic(fmt.Sprintf("linalg: RepackW4A8Row4 packed len %d < N*bytesPerRow = %d", len(packed), N*bpr))
	}
	out := make([]byte, N*bpr)
	for q := 0; q < N/4; q++ {
		base := q * 4 * bpr
		repackInt4Row4Quad(out[base:base+4*bpr], packed[base:base+4*bpr], K)
	}
	return out
}

// repackInt4Row4ScalesQuadF16 interleaves one quad's binary16 scales into LayoutRow4 order.
func repackInt4Row4ScalesQuadF16(dst, src []uint16, nGroups int) {
	shape.RequireLen("repackInt4Row4ScalesQuadF16", "dst", len(dst), 4*nGroups)
	shape.RequireLen("repackInt4Row4ScalesQuadF16", "src", len(src), 4*nGroups)
	for g := range nGroups {
		for r := range 4 {
			dst[4*g+r] = src[r*nGroups+g]
		}
	}
}

// repackW4A8Row4Scales interleaves f32 scales into LayoutRow4 order.
func repackW4A8Row4Scales(scales []float32, N, K, group int) []float32 {
	if group != 32 || N%4 != 0 || K%group != 0 {
		panic(fmt.Sprintf("linalg: repackW4A8Row4Scales requires group=32, N%%4==0, K%%group==0 (N=%d K=%d group=%d)", N, K, group))
	}
	nGroups, _ := groupsFor(K, group)
	if len(scales) < N*nGroups {
		panic(fmt.Sprintf("linalg: repackW4A8Row4Scales scales len %d < N*nGroups = %d", len(scales), N*nGroups))
	}
	out := make([]float32, N*nGroups)
	for q := 0; q < N/4; q++ {
		base := q * 4 * nGroups
		repackInt4Row4ScalesQuad(out[base:base+4*nGroups], scales[base:base+4*nGroups], nGroups)
	}
	return out
}

// RepackW4A8Row4ScalesF16 interleaves binary16 scales into LayoutRow4 order.
func RepackW4A8Row4ScalesF16(scales []uint16, N, K, group int) []uint16 {
	if group != 32 || N%4 != 0 || K%group != 0 {
		panic(fmt.Sprintf("linalg: RepackW4A8Row4ScalesF16 requires group=32, N%%4==0, K%%group==0 (N=%d K=%d group=%d)", N, K, group))
	}
	nGroups, _ := groupsFor(K, group)
	if len(scales) < N*nGroups {
		panic(fmt.Sprintf("linalg: RepackW4A8Row4ScalesF16 scales len %d < N*nGroups = %d", len(scales), N*nGroups))
	}
	out := make([]uint16, N*nGroups)
	for q := 0; q < N/4; q++ {
		base := q * 4 * nGroups
		repackInt4Row4ScalesQuadF16(out[base:base+4*nGroups], scales[base:base+4*nGroups], nGroups)
	}
	return out
}

// repackInt4Row4InPlace is RepackInt4InPlace's LayoutRow4 form on amd64.
func repackInt4Row4InPlace(q4 []byte, q4s []uint16, rows, cols, group int) (WeightMat, bool) {
	if !int4Row4Usable(rows, cols, group) {
		return WeightMat{}, false
	}
	nGroups, bpr := groupsFor(cols, group)
	shape.RequireExactLen("RepackInt4InPlace(LayoutRow4)", "q4", len(q4), shape.Mul(rows, bpr))
	shape.RequireExactLen("RepackInt4InPlace(LayoutRow4)", "q4s", len(q4s), shape.Mul(rows, nGroups))
	nibScratch := make([]byte, 4*bpr)
	scaleScratch := make([]uint16, 4*nGroups)
	for q := 0; q < rows/4; q++ {
		base := q * 4 * bpr
		quad := q4[base : base+4*bpr]
		copy(nibScratch, quad)
		repackInt4Row4Quad(quad, nibScratch, cols)
	}
	for q := 0; q < rows/4; q++ {
		base := q * 4 * nGroups
		quad := q4s[base : base+4*nGroups]
		copy(scaleScratch, quad)
		repackInt4Row4ScalesQuadF16(quad, scaleScratch, nGroups)
	}
	return WeightMat{
		rows:           rows,
		cols:           cols,
		group:          group,
		q4Row4:         q4,
		q4Row4Scales16: q4s,
	}, true
}

// w16QuadPool holds the per-span 4-row int16 buffer for LayoutRow4 prefill tiling.
var w16QuadPool = sync.Pool{New: func() any { b := make([]int16, 0); return &b }}

// matmulBTW4A8Row4F16Q dispatches a LayoutRow4 int4 matmul on amd64 for any M >= 1.
// Bit-identical to canonical dotW4A8FoldAVX2 on widened scales.
func matmulBTW4A8Row4F16Q(ws *Workspace, q *ActQ, w4Row4 []byte, s4 []uint16, dst []float32, M, K, N, group int) {
	if q.Group > 0 {
		matmulW4A8GroupedQ(ws, q, int4Layout{r4: w4Row4, r4S16: s4, group: group, K: K}, dst, M, N)
		return
	}
	if group != 32 || N%4 != 0 || K%group != 0 || K < group {
		panic(fmt.Sprintf("linalg: matmulBTW4A8Row4F16Q requires group=32, N%%4==0, K a multiple of 32 (K=%d N=%d group=%d)", K, N, group))
	}
	nGroups, bpr := groupsFor(K, group)
	nQuads := N / 4
	aq, aScales := q.Q, q.S
	if M == 1 {
		aScale := aScales[0]
		if aScale == 0 {
			for j := range N {
				dst[j] = 0
			}
			return
		}
		if N*K < ws.thr() || nQuads < 2 {
			w4a8Row4SpanF16(aq[:K], aScale, w4Row4, s4, dst, nGroups, bpr, 0, nQuads)
			return
		}
		ws.parallel(N, func(j0, j1 int) {
			w4a8Row4SpanF16(aq[:K], aScale, w4Row4, s4, dst, nGroups, bpr, j0/4, j1/4)
		})
		return
	}
	span := func(q0, q1 int) {
		if q0 >= q1 {
			return
		}
		mDone := w4a8Row4TileRowsPanel(aq, aScales, w4Row4, s4, dst, M, K, N, nGroups, bpr, q0, q1, w4a8TilePanelBytes)
		for i := mDone; i < M; i++ {
			aScale := aScales[i]
			drow := dst[i*N : i*N+N]
			if aScale == 0 {
				clear(drow[q0*4 : q1*4])
				continue
			}
			w4a8Row4SpanF16(aq[i*K:i*K+K], aScale, w4Row4, s4, drow, nGroups, bpr, q0, q1)
		}
	}
	if M*N*K < ws.thr() || nQuads < 2 {
		span(0, nQuads)
		return
	}
	ws.parallel(N, func(j0, j1 int) {
		span(j0/4, j1/4)
	})
}

func w4a8Row4SpanF16(aq []int8, aScale float32, w4Row4 []byte, s4 []uint16, dst []float32, nGroups, bpr, q0, q1 int) {
	if q0 >= q1 {
		return
	}
	var out [4]float32
	for q := q0; q < q1; q++ {
		blk := w4Row4[q*4*bpr : q*4*bpr+4*bpr]
		sb := s4[q*4*nGroups : q*4*nGroups+4*nGroups]
		dotW4A8Row4FoldF16AVX2(&aq[0], &blk[0], &sb[0], &out[0], nGroups)
		dst[q*4] = out[0] * aScale
		dst[q*4+1] = out[1] * aScale
		dst[q*4+2] = out[2] * aScale
		dst[q*4+3] = out[3] * aScale
	}
}

// w4a8Row4TileRowsPanel is w4a8TileRowsPanel over LayoutRow4 weights: each quad is unpacked once per panel
// pass, and each of its rows runs the 8-row tile, then one 4-row tile when M%8 >= 4. It covers the first M&^3
// rows; the rest are the caller's.
func w4a8Row4TileRowsPanel(aq []int8, aScales []float32, w4Row4 []byte, s4 []uint16, dst []float32, M, K, N, nGroups, bpr, q0, q1, panelBytes int) int {
	if M < 4 {
		return 0
	}
	mFull := M &^ 3
	wp := w16QuadPool.Get().(*[]int16)
	needW := 4 * nGroups * 32
	if cap(*wp) < needW {
		*wp = make([]int16, needW)
	}
	w16Quad := (*wp)[:needW]
	defer w16QuadPool.Put(wp)

	sp := getScaleBuf(8 * nGroups) // 4*nGroups interleaved widened + 4*nGroups de-interleaved per row
	sbuf := *sp
	sInter := sbuf[:4*nGroups]
	sRows := sbuf[4*nGroups : 8*nGroups]
	defer scaleBufPool.Put(sp)

	var out [8]float32
	m8 := M &^ 7
	mb := w4a8PanelRows(panelBytes, K)
	for i0 := 0; i0 < mFull; i0 += mb {
		i1 := min(i0+mb, m8)
		tail4 := mFull > m8 && i0+mb >= mFull
		for q := q0; q < q1; q++ {
			blk := w4Row4[q*4*bpr : q*4*bpr+4*bpr]
			sb := s4[q*4*nGroups : q*4*nGroups+4*nGroups]
			unpackW4A8Row4QuadI16AVX2(&blk[0], &w16Quad[0], nGroups)
			widenF16(sInter, sb)
			for g := range nGroups {
				sRows[0*nGroups+g] = sInter[4*g+0]
				sRows[1*nGroups+g] = sInter[4*g+1]
				sRows[2*nGroups+g] = sInter[4*g+2]
				sRows[3*nGroups+g] = sInter[4*g+3]
			}
			for r := range 4 {
				j := q*4 + r
				w16 := w16Quad[r*nGroups*32 : (r+1)*nGroups*32]
				srow := sRows[r*nGroups : (r+1)*nGroups]
				for i := i0; i < i1; i += 8 {
					dotW4A8Tile8RowW16AVX2(&aq[i*K], K, &w16[0], &srow[0], &out[0], nGroups)
					for m := range 8 {
						if aScale := aScales[i+m]; aScale == 0 {
							dst[(i+m)*N+j] = 0
						} else {
							dst[(i+m)*N+j] = out[m] * aScale
						}
					}
				}
				if tail4 {
					dotW4A8Tile4RowW16AVX2(&aq[i1*K], K, &w16[0], &srow[0], &out[0], nGroups)
					for m := range 4 {
						if aScale := aScales[i1+m]; aScale == 0 {
							dst[(i1+m)*N+j] = 0
						} else {
							dst[(i1+m)*N+j] = out[m] * aScale
						}
					}
				}
			}
		}
	}
	return mFull
}

func w4a8BatchCorr(_ *Workspace, _ []int8, _, _, _, _ int, _ []w4a8Op) []int32 { return nil }

// w4a8BatchRow4Span is called from MatmulBTW4A8Batch on amd64 when op.Row4 != nil.
func w4a8BatchRow4Span(aq []int8, _ []int32, aScale float32, row4 []byte, row4Scales, dst []float32, nGroups, bpr, q0, q1 int) {
	if q0 >= q1 {
		return
	}
	var out [4]float32
	for q := q0; q < q1; q++ {
		blk := row4[q*4*bpr : q*4*bpr+4*bpr]
		sb := row4Scales[q*4*nGroups : q*4*nGroups+4*nGroups]
		dotW4A8Row4FoldAVX2(&aq[0], &blk[0], &sb[0], &out[0], nGroups)
		dst[q*4] = out[0] * aScale
		dst[q*4+1] = out[1] * aScale
		dst[q*4+2] = out[2] * aScale
		dst[q*4+3] = out[3] * aScale
	}
}

// w4a8BatchRow4SpanF16 is called from MatmulBTW4A8Batch on amd64 when op.Row4 != nil.
func w4a8BatchRow4SpanF16(aq []int8, _ []int32, aScale float32, row4 []byte, s4 []uint16, dst []float32, nGroups, bpr, q0, q1 int) {
	w4a8Row4SpanF16(aq, aScale, row4, s4, dst, nGroups, bpr, q0, q1)
}

func w4a8BatchRow4TileSpan(aq []int8, aScales []float32, row4 []byte, row4Scales, dst []float32, M, K, N, nGroups, bpr, q0, q1 int) {
	if q0 >= q1 {
		return
	}
	for i := range M {
		aScale := aScales[i]
		drow := dst[i*N : i*N+N]
		if aScale == 0 {
			clear(drow[q0*4 : q1*4])
			continue
		}
		w4a8BatchRow4Span(aq[i*K:i*K+K], nil, aScale, row4, row4Scales, drow, nGroups, bpr, q0, q1)
	}
}

func w4a8BatchRow4TileSpanF16(aq []int8, aScales []float32, w4Row4 []byte, s4 []uint16, dst []float32, M, K, N, nGroups, bpr, q0, q1 int) {
	if q0 >= q1 {
		return
	}
	mDone := w4a8Row4TileRowsPanel(aq, aScales, w4Row4, s4, dst, M, K, N, nGroups, bpr, q0, q1, w4a8TilePanelBytes)
	for i := mDone; i < M; i++ {
		aScale := aScales[i]
		drow := dst[i*N : i*N+N]
		if aScale == 0 {
			clear(drow[q0*4 : q1*4])
			continue
		}
		w4a8Row4SpanF16(aq[i*K:i*K+K], aScale, w4Row4, s4, drow, nGroups, bpr, q0, q1)
	}
}
