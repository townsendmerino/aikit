//go:build amd64

package linalg

import (
	"sync"

	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
)

// unpackW4A8RowI16AVX2 writes a canonical int4 weight row's nGroups*32 weights, centred and sign-extended
// to int16, into dst (64 bytes per group: the group's low 16 weights, then its high 16). Only safe when
// cpufeat.HasAVX2. See dot_w4a8_tile_amd64.s.
//
//go:noescape
func unpackW4A8RowI16AVX2(packed *byte, dst *int16, nGroups int)

// dotW4A8Tile4RowW16AVX2 computes four W4A8 outputs in one call — four activation rows, actStride bytes
// apart, against one weight row already unpacked by unpackW4A8RowI16AVX2 — into dst[0..3] (before the
// activation scale, bit-identical to four calls of dotW4A8FoldAVX2). nGroups is K/32 and any ragged final
// group is the caller's. Only safe when cpufeat.HasAVX2. See dot_w4a8_tile_amd64.s.
//
//go:noescape
func dotW4A8Tile4RowW16AVX2(act *int8, actStride int, w16 *int16, scales *float32, dst *float32, nGroups int)

// w16RowPool holds the per-call int16 row w4a8TileRowsPanel unpacks into (K*2 bytes, 17.5 KB at K = 8960),
// so a weight row is unpacked once per panel pass rather than once per tile of activation rows.
var w16RowPool = sync.Pool{New: func() any { b := make([]int16, 0); return &b }}

// w4a8TileRows runs this core's activation-blocked tile over the leading
// activation rows for every column of this span, and returns how many rows it
// took: w4a8TileRowsVNNI on an AVX-512 VNNI core, else the AVX2 tile over the
// first M&^3 rows. The leftover rows are the caller's.
//
// THE cpufeat.HasAVX512VNNIVL EXCLUSION OF THE AVX2 TILE IS NOT REDUNDANT, and it is the subtle part.
// dotW4A8 prefers dotW4A8FoldAVX512VNNI over the AVX2 kernel where VNNI exists,
// and that kernel's int32 lane partials come from VPDPBUSD's 4-byte lanes where the
// AVX2 one's come from VPMADDWD pairs — a different summation order, so the two are
// not bit-identical (they agree to f32 ULP noise since the 2026-09-24 int32-centering
// fix, dot_w4a8_avx512vnni_amd64.go; before it they differed by far more). This tile is
// built on the AVX2 fold. Letting it run at M>1 on a VNNI host while M=1 kept the
// VNNI kernel would make the result depend on M, which is precisely the property
// TestMatmulBTW4A8_MConsistent exists to forbid and which goinfer's speculative
// verify relies on. A VNNI core therefore takes the tile built on its own fold,
// w4a8TileRowsVNNI, and never this one.
func w4a8TileRows(aq []int8, aScales []float32, w4 []byte, wScales, dst []float32, M, K, N, group, nGroups, bpr, j0, j1 int) int {
	if cpufeat.HasAVX512VNNIVL {
		if group != 32 {
			return 0
		}
		return w4a8TileRowsVNNI(aq, aScales, w4, wScales, dst, M, K, N, nGroups, bpr, j0, j1)
	}
	return w4a8TileRowsPanel(aq, aScales, w4, wScales, dst, M, K, N, group, nGroups, bpr, j0, j1, w4a8TilePanelBytes)
}

// dotW4A8Tile8RowW16AVX2 is dotW4A8Tile4RowW16AVX2 over eight activation rows, actStride bytes apart, into
// dst[0..7], bit-identical to it row for row. Only safe when cpufeat.HasAVX2. See dot_w4a8_tile8_amd64.s.
//
//go:noescape
func dotW4A8Tile8RowW16AVX2(act *int8, actStride int, w16 *int16, scales *float32, dst *float32, nGroups int)

// w4a8TilePanelBytes sets the activation rows one pass of a span's columns sweeps, so the panel stays in the
// core's L2 while every column of the span reads it, instead of each column re-reading all M rows from L3 or
// DRAM (34.9 MB at M = 3900, K = 8960). A panel is w4a8PanelRows(panelBytes, K) rows: this bound's row count
// rounded up to a multiple of 8, so a panel can run up to 4 rows (4*K bytes) past it. The largest such panel on
// the Qwen shapes is 148 KB (K = 18944, 8 rows). Two SMT siblings' panels plus their unpacked weight rows
// (2 * 37 KB at that K) come to about 370 KB: inside a 512 KB per-core L2 (Zen 3), but over a 256 KB one (an
// i5-8257U's). Only the order outputs are written changes; each output is still one tile call over all of K, so
// the result is bit-identical.
const w4a8TilePanelBytes = 128 << 10

// w4a8PanelRows is the activation rows of one panel: panelBytes/K rounded down to a multiple of 4 (at least 4),
// then up to a multiple of 8, so the 8-row tile never straddles two panels and no weight row is unpacked more
// often than with the multiple of 4.
func w4a8PanelRows(panelBytes, K int) int {
	return (max(4, (panelBytes/K)&^3) + 7) &^ 7
}

// w4a8TileRowsPanel is w4a8TileRows with the activation panel bound given. It covers the first M&^3 rows: within
// each panel, 8-row tiles, then one 4-row tile when M%8 >= 4 (always in the last panel, since panels are whole
// multiples of 8 rows); the M%4 rows left are the caller's. Both tiles are bit-identical to the one-row AVX2 fold
// row for row, so the result does not depend on M.
func w4a8TileRowsPanel(aq []int8, aScales []float32, w4 []byte, wScales, dst []float32, M, K, N, group, nGroups, bpr, j0, j1, panelBytes int) int {
	if !cpufeat.HasAVX2 || cpufeat.HasAVX512VNNIVL || M < 4 || group != 32 || K < 32 {
		return 0
	}
	mFull := M &^ 3
	m8 := M &^ 7
	nFull := K / 32
	wp := w16RowPool.Get().(*[]int16)
	if cap(*wp) < nFull*32 {
		*wp = make([]int16, nFull*32)
	}
	w16 := (*wp)[:nFull*32]
	defer w16RowPool.Put(wp)
	mb := w4a8PanelRows(panelBytes, K)
	for i0 := 0; i0 < mFull; i0 += mb {
		i1 := min(i0+mb, m8)
		tail4 := mFull > m8 && i0+mb >= mFull
		if nFull*32 == K {
			w4a8TilePanelFull(aq, aScales, w4, wScales, w16, dst, K, N, nGroups, bpr, i0, i1, tail4, j0, j1)
		} else {
			w4a8TilePanelRagged(aq, aScales, w4, wScales, w16, dst, K, N, nGroups, bpr, i0, i1, tail4, j0, j1)
		}
	}
	return mFull
}

// w4a8TilePanelFull runs one panel for a K that is a whole number of groups: 8-row tiles over rows [i0, i1), then,
// when tail4, one 4-row tile over rows i1..i1+3, for every column of [j0, j1).
func w4a8TilePanelFull(aq []int8, aScales []float32, w4 []byte, wScales []float32, w16 []int16, dst []float32, K, N, nGroups, bpr, i0, i1 int, tail4 bool, j0, j1 int) {
	var out [8]float32
	for j := j0; j < j1; j++ {
		prow := w4[j*bpr : j*bpr+bpr]
		srow := wScales[j*nGroups : j*nGroups+nGroups]
		unpackW4A8RowI16AVX2(&prow[0], &w16[0], nGroups)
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

// w4a8TilePanelRagged is w4a8TilePanelFull for a K with a partial final group, which each row adds after the
// kernel's total exactly as dotW4A8 does it after the AVX2 kernel (same nibble extraction, same scales[nFull],
// added in the same place), so a K%32 != 0 shape stays bit-identical too.
func w4a8TilePanelRagged(aq []int8, aScales []float32, w4 []byte, wScales []float32, w16 []int16, dst []float32, K, N, nGroups, bpr, i0, i1 int, tail4 bool, j0, j1 int) {
	nFull := K / 32
	done := nFull * 32
	var out [8]float32
	rowsOut := func(prow []byte, srow []float32, i, rows, j int) {
		for m := range rows {
			aScale := aScales[i+m]
			if aScale == 0 {
				dst[(i+m)*N+j] = 0
				continue
			}
			arow := aq[(i+m)*K : (i+m)*K+K]
			var acc int32
			for k := done; k < K; k++ {
				b := prow[k>>1]
				nib := b & 0x0F
				if k&1 == 1 {
					nib = b >> 4
				}
				acc += int32(arow[k]) * int32(int(nib)-8)
			}
			total := out[m]
			total += float32(acc) * srow[nFull]
			dst[(i+m)*N+j] = total * aScale
		}
	}
	for j := j0; j < j1; j++ {
		prow := w4[j*bpr : j*bpr+bpr]
		srow := wScales[j*nGroups : j*nGroups+nGroups]
		unpackW4A8RowI16AVX2(&prow[0], &w16[0], nFull)
		for i := i0; i < i1; i += 8 {
			dotW4A8Tile8RowW16AVX2(&aq[i*K], K, &w16[0], &srow[0], &out[0], nFull)
			rowsOut(prow, srow, i, 8, j)
		}
		if tail4 {
			dotW4A8Tile4RowW16AVX2(&aq[i1*K], K, &w16[0], &srow[0], &out[0], nFull)
			rowsOut(prow, srow, i1, 4, j)
		}
	}
}
