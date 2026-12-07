package linalg

import (
	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
	"github.com/townsendmerino/aikit/v2/internal/kernreg"
)

func kquantAdapters() []kernreg.Adapter {
	q4k := func() bool { return cpufeat.HasQ4KAVX2 }
	// n is nSB, the count of 256-weight super-blocks; the dispatchers pass nSB ≥ 1, and each
	// kernel tests nSB ≤ 0 before its loop.
	lengths := upTo(1, 9, 16, 17)
	// in is one row of nSB super-blocks of blockB bytes and its per-32 activations: 256
	// int8 codes, eight scales and (for the kinds with a minimum) eight scale·sum terms each.
	type in struct {
		row       []byte
		aq        []int8
		aS, asumf []float32
	}
	place := func(p *kernreg.Placer, nSB, blockB int, withMin bool, dOffs ...int) in {
		x := in{
			row: kernreg.Put(p, "row", kquantBlocks(nSB, blockB, dOffs...)),
			aq:  kernreg.Put(p, "aq", seqI8(nSB*qkK, 1)),
			aS:  kernreg.Put(p, "aS", seqF32(nSB*qkK/q4kGroup, 2)),
		}
		if withMin {
			x.asumf = kernreg.Put(p, "asumf", seqF32(nSB*qkK/q4kGroup, 3))
		}
		return x
	}
	return []kernreg.Adapter{
		{
			Symbol: "dotQ4KAVX2", Needs: q4k, Lengths: lengths,
			Call: func(p *kernreg.Placer, nSB int) any {
				x := place(p, nSB, q4kBlockB, true, 0, 2)
				return dotQ4KAVX2(ptr(x.row), ptr(x.aq), ptr(x.aS), ptr(x.asumf), nSB)
			},
		},
		{
			Symbol: "dotQ5KAVX2", Needs: q4k, Lengths: lengths,
			Call: func(p *kernreg.Placer, nSB int) any {
				x := place(p, nSB, q5kBlockB, true, 0, 2)
				return dotQ5KAVX2(ptr(x.row), ptr(x.aq), ptr(x.aS), ptr(x.asumf), nSB)
			},
		},
		{
			Symbol: "dotQ6KAVX2", Needs: q4k, Lengths: lengths,
			Call: func(p *kernreg.Placer, nSB int) any {
				x := place(p, nSB, q6kBlockB, false, 208)
				return dotQ6KAVX2(ptr(x.row), ptr(x.aq), ptr(x.aS), nSB)
			},
		},
		{
			Symbol: "q4kTile4AVX2", Needs: q4k, Lengths: lengths,
			Call: func(p *kernreg.Placer, nSB int) any { return kqTileCall(p, nSB, q4kBlockB, q4kTile4AVX2) },
		},
		{
			Symbol: "q5kTile4AVX2", Needs: q4k, Lengths: lengths,
			Call: func(p *kernreg.Placer, nSB int) any { return kqTileCall(p, nSB, q5kBlockB, q5kTile4AVX2) },
		},
		{
			Symbol: "q6kTile4AVX2", Needs: q4k, Lengths: lengths,
			Call: func(p *kernreg.Placer, nSB int) any {
				nG := nSB * qkK / q4kGroup
				w := kernreg.Put(p, "w", kquantBlocks(nSB, q6kBlockB, 208))
				aq := kernreg.Put(p, "aq", seqI8(4*nSB*qkK, 1))
				aS := kernreg.Put(p, "aS", seqF32(4*nG, 2))
				dst := kernreg.Put(p, "dst", make([]float32, 4))
				q6kTile4AVX2(ptr(w), ptr(aq), ptr(aS), 4*nG, nSB, ptr(dst), 4)
				return dst
			},
		},
	}
}

// kqTileCall places one weight row of nSB super-blocks of blockB bytes, four interleaved activation rows (4·nSB·256 codes) and
// their per-32 scales and asumf (rowStride apart), and runs tile, returning the four outputs.
func kqTileCall(p *kernreg.Placer, nSB, blockB int, tile func(w *byte, aq *int8, aS *float32, asumf *float32, rowStride int, nSB int, dst *float32, dstStride int)) any {
	nG := nSB * qkK / q4kGroup
	w := kernreg.Put(p, "w", kquantBlocks(nSB, blockB, 0, 2))
	aq := kernreg.Put(p, "aq", seqI8(4*nSB*qkK, 1))
	aS := kernreg.Put(p, "aS", seqF32(4*nG, 2))
	asumf := kernreg.Put(p, "asumf", seqF32(4*nG, 3))
	dst := kernreg.Put(p, "dst", make([]float32, 4))
	tile(ptr(w), ptr(aq), ptr(aS), ptr(asumf), 4*nG, nSB, ptr(dst), 4)
	return dst
}

// kquantBlocks is nSB super-blocks of blockB bytes from seqU8, with finite f16 scales
// written at each of the dOffs byte offsets (d, and dmin where the format has one), so the
// kernel's f32 arithmetic stays finite.
func kquantBlocks(nSB, blockB int, dOffs ...int) []byte {
	raw := seqU8(nSB*blockB, 3)
	for b := range nSB {
		for i, off := range dOffs {
			h := uint16(0x3C00 - 0x400*i) // 1.0, then 0.5
			raw[b*blockB+off], raw[b*blockB+off+1] = byte(h), byte(h>>8)
		}
	}
	return raw
}
