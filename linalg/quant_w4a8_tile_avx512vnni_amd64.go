//go:build amd64

package linalg

import (
	"encoding/binary"
	"sync"
	"unsafe"
)

// dotW4A8Tile8RowVNNI computes eight W4A8 outputs in one call — eight activation rows, actStride bytes apart,
// against one canonical int4 weight row — into dst[0..7] (before the activation scale), each bit-identical to
// dotW4A8FoldAVX512VNNI on that row. nGroups is K/32 and any ragged final group is the caller's. Only safe when
// cpufeat.HasAVX512VNNIVL. See dot_w4a8_tile_avx512vnni_amd64.s.
//
//go:noescape
func dotW4A8Tile8RowVNNI(act *int8, actStride int, packed *byte, scales *float32, dst *float32, nGroups int)

// dotW4A8Tile16PairVNNI computes sixteen W4A8 outputs in one call — the sixteen activation rows of a tile packed
// by packW4A8Tile16 against one canonical int4 weight row — into dst[0..15] (before the activation scale), each
// bit-identical to dotW4A8FoldAVX512VNNI on that row. nGroups is K/32. Only safe when cpufeat.HasAVX512VNNIVL.
//
//go:noescape
func dotW4A8Tile16PairVNNI(tile *byte, packed *byte, scales *float32, dst *float32, nGroups int)

// w4a8VNNITileBytes is one packed tile's size per 32-weight group: sixteen rows of 32 activations.
const w4a8VNNITileBytes = 16 * 32

// w4a8VNNIBlockBytes bounds the packed weight rows one pass of the activation tiles sweeps, so the block stays in
// the core's L2 while every tile reads it; the activation rows stream past once per block.
const w4a8VNNIBlockBytes = 256 << 10

// w4a8VNNITilePool holds the packed tile a span's worker fills (16*K bytes, 143 KB at K = 8960).
var w4a8VNNITilePool = sync.Pool{New: func() any { b := make([]byte, 0); return &b }}

// packW4A8Tile16 packs sixteen activation rows (K apart in aq) for dotW4A8Tile16PairVNNI: per group, eight 64-byte
// cells, cell p holding that group's 32 activations of row 2p then of row 2p+1, each byte XORed with 0x80 (the
// row's int8 value plus 128, as an unsigned byte).
func packW4A8Tile16(tile []byte, aq []int8, K, nGroups int) {
	const bias = 0x8080808080808080
	for r := range 16 {
		row := unsafe.Slice((*byte)(unsafe.Pointer(&aq[r*K])), nGroups*32)
		off := (r>>1)*64 + (r&1)*32
		for g := range nGroups {
			src := row[g*32 : g*32+32]
			dst := tile[g*w4a8VNNITileBytes+off : g*w4a8VNNITileBytes+off+32]
			binary.LittleEndian.PutUint64(dst[0:], binary.LittleEndian.Uint64(src[0:])^bias)
			binary.LittleEndian.PutUint64(dst[8:], binary.LittleEndian.Uint64(src[8:])^bias)
			binary.LittleEndian.PutUint64(dst[16:], binary.LittleEndian.Uint64(src[16:])^bias)
			binary.LittleEndian.PutUint64(dst[24:], binary.LittleEndian.Uint64(src[24:])^bias)
		}
	}
}

// w4a8TileRowsVNNI runs the AVX-512 VNNI tiles over the leading activation rows for every column of this span and
// returns how many rows they took: sixteen at a time, then one eight-row tile when at least eight remain. The
// leftover rows are the caller's, through dotW4A8, which selects dotW4A8FoldAVX512VNNI on the same hosts. Both
// tiles match that kernel bit for bit, so the result does not depend on M (TestMatmulBTW4A8_MConsistent).
//
// The span's weight rows are taken in blocks of w4a8VNNIBlockBytes and every tile runs over one block before the
// next, so a block is read from L2 by each tile and the activations pass once per block.
func w4a8TileRowsVNNI(aq []int8, aScales []float32, w4 []byte, wScales, dst []float32, M, K, N, nGroups, bpr, j0, j1 int) int {
	if M < 8 || K < 32 || j0 >= j1 {
		return 0
	}
	m16 := M &^ 15
	mFull := M &^ 7
	nFull := K / 32
	done := nFull * 32
	var out [16]float32
	var tile []byte
	if m16 > 0 {
		tp := w4a8VNNITilePool.Get().(*[]byte)
		if cap(*tp) < nFull*w4a8VNNITileBytes {
			*tp = make([]byte, nFull*w4a8VNNITileBytes)
		}
		tile = (*tp)[:nFull*w4a8VNNITileBytes]
		defer w4a8VNNITilePool.Put(tp)
	}
	// finish writes one tile's outputs for column j: the ragged final group as dotW4A8 mops it up after its
	// kernel, then the activation scale.
	finish := func(i, n, j int, prow []byte, srow []float32) {
		for m := range n {
			aScale := aScales[i+m]
			if aScale == 0 {
				dst[(i+m)*N+j] = 0
				continue
			}
			total := out[m]
			if done < K {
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
	nb := max(1, w4a8VNNIBlockBytes/bpr)
	for jb := j0; jb < j1; jb += nb {
		je := min(jb+nb, j1)
		for i := 0; i < m16; i += 16 {
			packW4A8Tile16(tile, aq[i*K:], K, nFull)
			for j := jb; j < je; j++ {
				prow := w4[j*bpr : j*bpr+bpr]
				srow := wScales[j*nGroups : j*nGroups+nGroups]
				dotW4A8Tile16PairVNNI(&tile[0], &prow[0], &srow[0], &out[0], nFull)
				finish(i, 16, j, prow, srow)
			}
		}
		if m16 < mFull {
			for j := jb; j < je; j++ {
				prow := w4[j*bpr : j*bpr+bpr]
				srow := wScales[j*nGroups : j*nGroups+nGroups]
				dotW4A8Tile8RowVNNI(&aq[m16*K], K, &prow[0], &srow[0], &out[0], nFull)
				finish(m16, 8, j, prow, srow)
			}
		}
	}
	return mFull
}
