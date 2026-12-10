//go:build amd64

package linalg

import (
	"sync"

	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
)

// u8Scratch is one tile call's working memory: the unpacked weight rows (per row nGroups*32 int8 and nGroups*8
// int32 corrections, 2 bytes a weight together) and the permuted activation panel (at most w4a8TilePanelBytes).
type u8Scratch struct {
	w8   []int8
	corr []int32
	au   []uint8
}

// weights returns room for rows unpacked weight rows of nGroups groups.
func (s *u8Scratch) weights(rows, nGroups int) ([]int8, []int32) {
	if cap(s.w8) < rows*nGroups*32 {
		s.w8 = make([]int8, rows*nGroups*32)
		s.corr = make([]int32, rows*nGroups*8)
	}
	return s.w8[:rows*nGroups*32], s.corr[:rows*nGroups*8]
}

func (s *u8Scratch) acts(n int) []uint8 {
	if cap(s.au) < n {
		s.au = make([]uint8, n)
	}
	return s.au[:n]
}

var u8ScratchPool = sync.Pool{New: func() any { return new(u8Scratch) }}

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

// w4a8TilePanelBytes bounds the activation rows one pass of a span's columns sweeps (rows * K int8 bytes), so
// the panel stays in the core's L2 while every column of the span reads it, instead of each column re-reading
// all M rows from L3 or DRAM (2.5 MB at M = 512, K = 4864; 34.9 MB at M = 3900, K = 8960). Sized at 128 KB
// so two SMT siblings' panels fit inside a 512 KB per-core L2 alongside unpacked weight rows. Only the order
// outputs are written changes; each output is still one tile call over all of K, so the result is bit-identical.
const w4a8TilePanelBytes = 128 << 10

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
	sp := u8ScratchPool.Get().(*u8Scratch)
	defer u8ScratchPool.Put(sp)
	mb := max(4, (panelBytes/K)&^3)
	w8, corr := sp.weights(1, nFull)
	au := sp.acts(min(mb, mFull) * done)
	for i0 := 0; i0 < mFull; i0 += mb {
		i1 := min(i0+mb, mFull)
		// The panel's rows, permuted and offset once for every column of the span.
		for i := i0; i < i1; i++ {
			permuteActU8AVX2(&aq[i*K], &au[(i-i0)*done], nFull)
		}
		for j := j0; j < j1; j++ {
			prow := w4[j*bpr : j*bpr+bpr]
			srow := wScales[j*nGroups : j*nGroups+nGroups]
			unpackW4A8RowU8AVX2(&prow[0], &w8[0], &corr[0], nFull)
			for i := i0; i < i1; i += 4 {
				dotW4A8Tile4RowU8AVX2(&au[(i-i0)*done], done, &w8[0], &corr[0], &srow[0], &out[0], nFull)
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
