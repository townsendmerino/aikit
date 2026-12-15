package linalg

import (
	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
	"github.com/townsendmerino/aikit/v2/internal/kernreg"
)

func w4a8Adapters() []kernreg.Adapter {
	avx2 := func() bool { return cpufeat.HasAVX2 }
	vnni := func() bool { return cpufeat.HasAVX512VNNIVL }
	// row is the adapter of a single-row kernel taking (act, packed, scales, nGroups).
	row := func(sym string, needs func() bool, groups []int, k func(act *int8, packed *byte, scales *float32, nGroups int) float32) kernreg.Adapter {
		return kernreg.Adapter{
			Symbol: sym, Needs: needs, Lengths: groups,
			Call: func(p *kernreg.Placer, g int) any {
				act, packed, scales := w4a8Row(p, g)
				return k(ptr(act), ptr(packed), ptr(scales), g)
			},
		}
	}
	// tile is the adapter of a four-activation-row kernel against one weight row.
	tile := func(sym string, k func(act *int8, actStride int, packed *byte, scales *float32, dst *float32, nGroups int)) kernreg.Adapter {
		shapes := w4a8TileShapes(1)
		return kernreg.Adapter{
			Symbol: sym, Needs: avx2, Lengths: w4a8Indices(len(shapes)),
			Call: func(p *kernreg.Placer, i int) any {
				s := shapes[i]
				K := 32 * s.nGroups
				stride := K + s.actPad
				act := kernreg.Put(p, "act", seqI8(3*stride+K, 1))
				packed, scales := kernreg.Put(p, "packed", seqU8(16*s.nGroups, 2)), kernreg.Put(p, "scales", seqF32(s.nGroups, 3))
				dst := kernreg.Put(p, "dst", make([]float32, 4))
				k(ptr(act), stride, ptr(packed), ptr(scales), ptr(dst), s.nGroups)
				return dst
			},
		}
	}
	return []kernreg.Adapter{
		// The loops run at least once: nGroups >= 1 (dotW4A8 calls with K >= 32).
		row("dotW4A8FoldAVX2", avx2, w4a8Groups(1, 1), dotW4A8FoldAVX2),
		// Two groups per pass; nGroups must be even.
		row("dotW4A8Fold2AccAVX2", avx2, w4a8Groups(2, 2), dotW4A8Fold2AccAVX2),
		row("dotW4A8SplitHalfAVX2", avx2, w4a8Groups(1, 1), dotW4A8SplitHalfAVX2),
		// Tests nGroups for zero itself.
		row("dotW4A8FoldAVX512VNNI", vnni, w4a8Groups(0, 1), dotW4A8FoldAVX512VNNI),
		{
			// Two groups per pass, then a one-group tail; zero is handled.
			Symbol: "dotW4A8SplitHalfScaledAVX2", Needs: avx2, Lengths: w4a8Groups(0, 1),
			Call: func(p *kernreg.Placer, g int) any {
				act, packed, scales := w4a8Row(p, g)
				aScales := kernreg.Put(p, "aScales", seqF32(g, 4))
				return dotW4A8SplitHalfScaledAVX2(ptr(act), ptr(packed), ptr(scales), ptr(aScales), g)
			},
		},
		{
			// n8 blocks of eight halves; zero is handled.
			Symbol: "cvtF16ToF32x8F16C", Needs: func() bool { return cpufeat.HasF16C }, Lengths: upTo(1, 40, 127, 128, 129),
			Call: func(p *kernreg.Placer, n8 int) any {
				src := kernreg.Put(p, "src", w4a8SeqU16(8*n8, 1))
				dst := kernreg.Put(p, "dst", make([]float32, 8*n8))
				cvtF16ToF32x8F16C(ptr(dst), ptr(src), n8)
				return dst
			},
		},
		{
			// Widens the nGroups scales into buf eight at a time, the last block
			// overlapping, so nGroups >= 8 (dotW4A8F16Row's guard); buf holds nGroups.
			Symbol: "dotW4A8FoldF16RowAVX2", Needs: func() bool { return cpufeat.HasAVX2 && cpufeat.HasF16C }, Lengths: w4a8Groups(8, 1),
			Call: func(p *kernreg.Placer, g int) any {
				act, packed := kernreg.Put(p, "act", seqI8(32*g, 1)), kernreg.Put(p, "packed", seqU8(16*g, 2))
				scales := kernreg.Put(p, "scales", w4a8SeqU16(g, 3))
				buf := kernreg.Put(p, "buf", make([]float32, g))
				return []any{dotW4A8FoldF16RowAVX2(ptr(act), ptr(packed), ptr(scales), g, ptr(buf)), buf}
			},
		},
		tile("dotW4A8SplitHalfTile4RowAVX2", dotW4A8SplitHalfTile4RowAVX2),
		{
			// One canonical int4 row unpacked to centred int16: 32 int16 (64 bytes) per group.
			Symbol: "unpackW4A8RowI16AVX2", Needs: avx2, Lengths: w4a8Groups(1, 1),
			Call: func(p *kernreg.Placer, g int) any {
				packed := kernreg.Put(p, "packed", seqU8(16*g, 2))
				dst := kernreg.Put(p, "dst", make([]int16, 32*g))
				unpackW4A8RowI16AVX2(ptr(packed), ptr(dst), g)
				return dst
			},
		},
		{
			// Four activation rows against one unpacked int16 weight row: 4 outputs.
			Symbol: "dotW4A8Tile4RowW16AVX2", Needs: avx2, Lengths: w4a8Indices(len(w4a8TileShapes(1))),
			Call: func(p *kernreg.Placer, i int) any {
				shapes := w4a8TileShapes(1)
				s := shapes[i]
				K := 32 * s.nGroups
				stride := K + s.actPad
				act := kernreg.Put(p, "act", seqI8(3*stride+K, 1))
				packed := kernreg.Put(p, "packed", seqU8(16*s.nGroups, 2))
				w16 := kernreg.Put(p, "w16", make([]int16, K))
				unpackW4A8RowI16AVX2(ptr(packed), ptr(w16), s.nGroups)
				scales := kernreg.Put(p, "scales", seqF32(s.nGroups, 3))
				dst := kernreg.Put(p, "dst", make([]float32, 4))
				dotW4A8Tile4RowW16AVX2(ptr(act), stride, ptr(w16), ptr(scales), ptr(dst), s.nGroups)
				return dst
			},
		},
		{
			// Eight activation rows against one unpacked int16 weight row: 8 outputs.
			Symbol: "dotW4A8Tile8RowW16AVX2", Needs: avx2, Lengths: w4a8Indices(len(w4a8TileShapes(1))),
			Call: func(p *kernreg.Placer, i int) any {
				s := w4a8TileShapes(1)[i]
				K := 32 * s.nGroups
				stride := K + s.actPad
				act := kernreg.Put(p, "act", seqI8(7*stride+K, 1))
				packed := kernreg.Put(p, "packed", seqU8(16*s.nGroups, 2))
				w16 := kernreg.Put(p, "w16", make([]int16, K))
				unpackW4A8RowI16AVX2(ptr(packed), ptr(w16), s.nGroups)
				scales := kernreg.Put(p, "scales", seqF32(s.nGroups, 3))
				dst := kernreg.Put(p, "dst", make([]float32, 8))
				dotW4A8Tile8RowW16AVX2(ptr(act), stride, ptr(w16), ptr(scales), ptr(dst), s.nGroups)
				return dst
			},
		},
		{
			// Eight activation rows against one canonical int4 weight row: 8 outputs. Tests
			// nGroups for zero itself.
			Symbol: "dotW4A8Tile8RowVNNI", Needs: vnni, Lengths: w4a8Indices(len(w4a8TileShapes(0))),
			Call: func(p *kernreg.Placer, i int) any {
				s := w4a8TileShapes(0)[i]
				K := 32 * s.nGroups
				stride := K + s.actPad
				act := kernreg.Put(p, "act", seqI8(7*stride+K, 1))
				packed, scales := kernreg.Put(p, "packed", seqU8(16*s.nGroups, 2)), kernreg.Put(p, "scales", seqF32(s.nGroups, 3))
				dst := kernreg.Put(p, "dst", make([]float32, 8))
				dotW4A8Tile8RowVNNI(ptr(act), stride, ptr(packed), ptr(scales), ptr(dst), s.nGroups)
				return dst
			},
		},
		{
			// A packed sixteen-row tile (512 bytes per group) against one canonical int4 weight
			// row: 16 outputs. Tests nGroups for zero itself.
			Symbol: "dotW4A8Tile16PairVNNI", Needs: vnni, Lengths: w4a8Groups(0, 1),
			Call: func(p *kernreg.Placer, g int) any {
				tile := kernreg.Put(p, "tile", seqU8(w4a8VNNITileBytes*g, 1))
				packed, scales := kernreg.Put(p, "packed", seqU8(16*g, 2)), kernreg.Put(p, "scales", seqF32(g, 3))
				dst := kernreg.Put(p, "dst", make([]float32, 16))
				dotW4A8Tile16PairVNNI(ptr(tile), ptr(packed), ptr(scales), ptr(dst), g)
				return dst
			},
		},
		{
			Symbol: "dotW4A8Row4FoldAVX2", Needs: avx2, Lengths: w4a8Groups(1, 1),
			Call: func(p *kernreg.Placer, g int) any {
				act := kernreg.Put(p, "act", seqI8(32*g, 1))
				packed := kernreg.Put(p, "packed4", seqU8(64*g, 2))
				scales := kernreg.Put(p, "scales4", seqF32(4*g, 3))
				dst := kernreg.Put(p, "dst", make([]float32, 4))
				dotW4A8Row4FoldAVX2(ptr(act), ptr(packed), ptr(scales), ptr(dst), g)
				return dst
			},
		},
		{
			Symbol: "dotW4A8Row4FoldF16AVX2", Needs: func() bool { return cpufeat.HasAVX2 && cpufeat.HasF16C }, Lengths: w4a8Groups(1, 1),
			Call: func(p *kernreg.Placer, g int) any {
				act := kernreg.Put(p, "act", seqI8(32*g, 1))
				packed := kernreg.Put(p, "packed4", seqU8(64*g, 2))
				scales := kernreg.Put(p, "scales4", w4a8SeqU16(4*g, 3))
				dst := kernreg.Put(p, "dst", make([]float32, 4))
				dotW4A8Row4FoldF16AVX2(ptr(act), ptr(packed), ptr(scales), ptr(dst), g)
				return dst
			},
		},
		{
			Symbol: "unpackW4A8Row4QuadI16AVX2", Needs: avx2, Lengths: w4a8Groups(1, 1),
			Call: func(p *kernreg.Placer, g int) any {
				packed := kernreg.Put(p, "packed4", seqU8(64*g, 2))
				dst := kernreg.Put(p, "dst", make([]int16, 4*32*g))
				unpackW4A8Row4QuadI16AVX2(ptr(packed), ptr(dst), g)
				return dst
			},
		},
	}
}
