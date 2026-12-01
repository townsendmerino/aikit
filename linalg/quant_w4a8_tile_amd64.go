//go:build amd64

package linalg

import (
	"math"
	"sync"

	"github.com/townsendmerino/aikit/internal/cpufeat"
)

// dotW4A8Tile4RowAVX2 computes four W4A8 outputs in one call — four activation
// rows, actStride bytes apart, against ONE weight row — into dst[0..3] (before
// the activation scale, exactly as dotW4A8FoldAVX2 returns it). nGroups is K/32
// and any ragged final group is the caller's, as it already is for
// dotW4A8FoldAVX2. Only safe when cpufeat.HasAVX2. See dot_w4a8_tile_amd64.s.
//
//go:noescape
func dotW4A8Tile4RowAVX2(act *int8, actStride int, packed *byte, scales *float32, dst *float32, nGroups int)

// unpackW4A8RowI16AVX2 writes a canonical int4 weight row's nGroups·32 weights, centred and sign-extended
// to int16, into dst (64 bytes per group: the group's low 16 weights, then its high 16). Only safe when
// cpufeat.HasAVX2. See dot_w4a8_tile_w16_amd64.s.
//
//go:noescape
func unpackW4A8RowI16AVX2(packed *byte, dst *int16, nGroups int)

// dotW4A8Tile4RowW16AVX2 is dotW4A8Tile4RowAVX2 over a row already unpacked by unpackW4A8RowI16AVX2:
// the same four outputs, bit for bit. Only safe when cpufeat.HasAVX2.
//
//go:noescape
func dotW4A8Tile4RowW16AVX2(act *int8, actStride int, w16 *int16, scales *float32, dst *float32, nGroups int)

// w16RowPool holds the per-call int16 row w4a8TileRows unpacks into (K·2 bytes, 17.5 KB at K = 8960),
// so a weight row is unpacked once per span rather than once per four activation rows.
var w16RowPool = sync.Pool{New: func() any { b := make([]int16, 0); return &b }}

// w4a8TileRows runs the AVX2 activation-blocked tile over the first M&^3
// activation rows for every column of this span, and returns how many rows it
// took. The leftover M%4 rows are the caller's.
//
// Column-outer, exactly like the span it replaces: for one weight row all four
// activation blocks are consumed before j advances, so B is still walked linearly
// and a weight row (K/2 bytes — 768 at K=1536) is re-read from L1 rather than
// from memory when M>4.
//
// THE cpufeat.HasAVX512VNNIVL EXCLUSION IS NOT REDUNDANT, and it is the subtle part.
// dotW4A8 prefers dotW4A8FoldAVX512VNNI over the AVX2 kernel where VNNI exists,
// and that kernel's int32 lane partials come from VPDPBUSD's 4-byte lanes where the
// AVX2 one's come from VPMADDWD pairs — a different summation order, so the two are
// not bit-identical (they agree to f32 ULP noise since the 2026-09-24 int32-centering
// fix, dot_w4a8_avx512vnni_amd64.go; before it they differed by far more). This tile is
// built on the AVX2 fold. Letting it run at M>1 on a VNNI host while M=1 kept the
// VNNI kernel would make the result depend on M, which is precisely the property
// TestMatmulBTW4A8_MConsistent exists to forbid and which goinfer's speculative
// verify relies on. Neither project box has VNNI, so this could not have been
// caught by measurement here; it is excluded by construction instead.
func w4a8TileRows(aq []int8, aScales []float32, w4 []byte, wScales, dst []float32, M, K, N, group, nGroups, bpr, j0, j1 int) int {
	panel := w4a8TilePanelBytes
	if panel/K < w4a8TilePanelMinRows {
		// A panel this short would cut M2's unpack reuse to a few blocks; a wide K keeps one panel.
		panel = math.MaxInt / 2
	}
	return w4a8TileRowsPanel(aq, aScales, w4, wScales, dst, M, K, N, group, nGroups, bpr, j0, j1, panel)
}

// w4a8TilePanelBytes bounds the activation rows one pass of a span's columns sweeps (rows × K int8 bytes), so
// the panel stays in the core's L2 while every column of the span reads it, instead of each column re-reading
// all M rows from L3 (2.5 MB at M = 512, K = 4864). Half of a Zen 3 core's 512 KB L2 (uncited: AMD 56665),
// leaving room for an SMT sibling's panel. Only the order outputs are computed in changes; each output is still
// one tile call over all of K, so the result is the same bits.
const w4a8TilePanelBytes = 128 << 10

// w4a8TilePanelMinRows is the shortest panel worth taking. Below it (K above 2,048 at the 128 KB bound) each
// panel would re-unpack every weight row for only a few activation blocks, so a wide K keeps one panel.
const w4a8TilePanelMinRows = 64

// w4a8TileRowsPanel is w4a8TileRows with the activation panel bound given: the M rows are taken in panels of
// panelBytes/K rows (a multiple of 4, at least 4), and the span's columns run over one panel before the next.
func w4a8TileRowsPanel(aq []int8, aScales []float32, w4 []byte, wScales, dst []float32, M, K, N, group, nGroups, bpr, j0, j1, panelBytes int) int {
	if !cpufeat.HasAVX2 || cpufeat.HasAVX512VNNIVL || M < 4 || group != 32 || K < 32 {
		return 0
	}
	mFull := M &^ 3
	nFull := K / 32
	done := nFull * 32
	var out [4]float32
	wp := w16RowPool.Get().(*[]int16)
	if cap(*wp) < nFull*32 {
		*wp = make([]int16, nFull*32)
	}
	w16 := (*wp)[:nFull*32]
	defer w16RowPool.Put(wp)
	mb := max(4, (panelBytes/K)&^3)
	for i0 := 0; i0 < mFull; i0 += mb {
		i1 := min(i0+mb, mFull)
		for j := j0; j < j1; j++ {
			prow := w4[j*bpr : j*bpr+bpr]
			srow := wScales[j*nGroups : j*nGroups+nGroups]
			unpackW4A8RowI16AVX2(&prow[0], &w16[0], nFull)
			for i := i0; i < i1; i += 4 {
				dotW4A8Tile4RowW16AVX2(&aq[i*K], K, &w16[0], &srow[0], &out[0], nFull)
				for m := range 4 {
					aScale := aScales[i+m]
					if aScale == 0 {
						dst[(i+m)*N+j] = 0
						continue
					}
					total := out[m]
					if done < K {
						// The ragged final group, mopped up exactly as dotW4A8 does
						// it after the AVX2 kernel — same nibble extraction, same
						// scales[nFull], added to the kernel's total in the same
						// place, so a K%32!=0 shape stays bit-identical too.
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
						total += float32(acc) * srow[nFull]
					}
					dst[(i+m)*N+j] = total * aScale
				}
			}
		}
	}
	return mFull
}
