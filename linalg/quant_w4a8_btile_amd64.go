//go:build amd64

package linalg

import "sync"

// w4a8ByteTileOff turns the byte-multiply W4A8 prompt tile off, so w4a8TileRowsPanel runs the int16 tile; for tests
// and benchmarks that compare the two.
var w4a8ByteTileOff bool

// unpackW4A8RowS8PermAVX2 writes a canonical int4 weight row's nGroups*32 weights, centred to signed bytes, into dst
// in the byte tile's per-group order (16-bit words interleaved from the group's two halves), and each group's eight
// lane corrections, 128·Σw over the lane's four weights, into corr. Only safe when cpufeat.HasAVX2.
// See dot_w4a8_btile_amd64.s.
//
//go:noescape
func unpackW4A8RowS8PermAVX2(packed *byte, dst *int8, corr *int32, nGroups int)

// permuteActRowU8AVX2 writes one activation row's nGroups*32 int8 values into dst as unsigned bytes (a + 128), in
// the byte tile's per-group order. Only safe when cpufeat.HasAVX2.
//
//go:noescape
func permuteActRowU8AVX2(src *int8, dst *uint8, nGroups int)

// dotW4A8Tile4RowB8AVX2 is dotW4A8Tile4RowW16AVX2 over permuteActRowU8AVX2's activation rows (actStride bytes apart)
// and one unpackW4A8RowS8PermAVX2 weight row with its lane corrections: four outputs, bit-identical to four calls of
// dotW4A8FoldAVX2. Only safe when cpufeat.HasAVX2.
//
//go:noescape
func dotW4A8Tile4RowB8AVX2(act *uint8, actStride int, w8 *int8, corr *int32, scales *float32, dst *float32, nGroups int)

// w4a8ByteScratch is one span's scratch: the permuted activation panel (panel rows · nFull·32 bytes), one unpacked
// weight row (nFull·32 bytes) and its lane corrections (nFull·8 int32).
type w4a8ByteScratch struct {
	act  []uint8
	w8   []int8
	corr []int32
}

var w4a8BytePool = sync.Pool{New: func() any { return new(w4a8ByteScratch) }}

// w4a8ByteTileRowsPanel is w4a8TileRowsPanel's body on the byte tile: the same panels, column order, ragged-group
// mop-up and activation-scale epilogue, so each output is the int16 tile's bits. The caller has checked the guard.
func w4a8ByteTileRowsPanel(aq []int8, aScales []float32, w4 []byte, wScales, dst []float32, M, K, N, nGroups, bpr, j0, j1, mb int) int {
	mFull := M &^ 3
	nFull := K / 32
	done := nFull * 32
	var out [4]float32
	s := w4a8BytePool.Get().(*w4a8ByteScratch)
	defer w4a8BytePool.Put(s)
	rows := min(mb, mFull)
	if cap(s.act) < rows*done {
		s.act = make([]uint8, rows*done)
	}
	if cap(s.w8) < done {
		s.w8 = make([]int8, done)
		s.corr = make([]int32, nFull*8)
	}
	act, w8, corr := s.act[:rows*done], s.w8[:done], s.corr[:nFull*8]
	for i0 := 0; i0 < mFull; i0 += mb {
		i1 := min(i0+mb, mFull)
		for i := i0; i < i1; i++ {
			permuteActRowU8AVX2(&aq[i*K], &act[(i-i0)*done], nFull)
		}
		for j := j0; j < j1; j++ {
			prow := w4[j*bpr : j*bpr+bpr]
			srow := wScales[j*nGroups : j*nGroups+nGroups]
			unpackW4A8RowS8PermAVX2(&prow[0], &w8[0], &corr[0], nFull)
			for i := i0; i < i1; i += 4 {
				dotW4A8Tile4RowB8AVX2(&act[(i-i0)*done], done, &w8[0], &corr[0], &srow[0], &out[0], nFull)
				for m := range 4 {
					aScale := aScales[i+m]
					if aScale == 0 {
						dst[(i+m)*N+j] = 0
						continue
					}
					total := out[m]
					if done < K {
						// The ragged final group, exactly as w4a8TileRowsPanel and dotW4A8 do it.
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
