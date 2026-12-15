//go:build amd64

package linalg

import "github.com/townsendmerino/aikit/v2/internal/cpufeat"

// dotW4A8Tile8RowW16AVX2 is dotW4A8Tile4RowW16AVX2 over eight activation rows, actStride bytes apart,
// into dst[0..7], bit-identical to it row for row. Only safe when cpufeat.HasAVX2. See
// dot_w4a8_tile8_amd64.s.
//
//go:noescape
func dotW4A8Tile8RowW16AVX2(act *int8, actStride int, w16 *int16, scales *float32, dst *float32, nGroups int)

// w4a8TileRowsPanel8 is w4a8TileRowsPanel with the 8-row tile: it covers the first M&^7 rows and returns how
// many rows it took. Its panel is w4a8TileRowsPanel's row count rounded up to a multiple of 8, so it never
// unpacks a weight row more often than the 4-row driver does (rounding down would, by up to 1.5x at K 8960),
// at the cost of up to 4 rows (4*K bytes) past panelBytes. It has no production
// caller; it is the benchmark and bit-identity arm for an 8-row M tile, and like w4a8TileRowsPanel it takes
// only K%32 == 0 shapes' full groups, so a ragged K returns 0 here.
func w4a8TileRowsPanel8(aq []int8, aScales []float32, w4 []byte, wScales, dst []float32, M, K, N, group, nGroups, bpr, j0, j1, panelBytes int) int {
	if !cpufeat.HasAVX2 || cpufeat.HasAVX512VNNIVL || M < 8 || group != 32 || K < 32 || K%32 != 0 {
		return 0
	}
	mFull := M &^ 7
	nFull := K / 32
	var out [8]float32
	wp := w16RowPool.Get().(*[]int16)
	if cap(*wp) < nFull*32 {
		*wp = make([]int16, nFull*32)
	}
	w16 := (*wp)[:nFull*32]
	defer w16RowPool.Put(wp)
	mb := (max(4, (panelBytes/K)&^3) + 7) &^ 7
	for i0 := 0; i0 < mFull; i0 += mb {
		i1 := min(i0+mb, mFull)
		for j := j0; j < j1; j++ {
			prow := w4[j*bpr : j*bpr+bpr]
			srow := wScales[j*nGroups : j*nGroups+nGroups]
			unpackW4A8RowI16AVX2(&prow[0], &w16[0], nFull)
			for i := i0; i < i1; i += 8 {
				dotW4A8Tile8RowW16AVX2(&aq[i*K], K, &w16[0], &srow[0], &out[0], nFull)
				for m := range 8 {
					if aScale := aScales[i+m]; aScale == 0 {
						dst[(i+m)*N+j] = 0
					} else {
						dst[(i+m)*N+j] = out[m] * aScale
					}
				}
			}
		}
	}
	return mFull
}
