package linalg

import (
	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
	"github.com/townsendmerino/aikit/v2/internal/kernreg"
)

func doti8Adapters() []kernreg.Adapter {
	dotProd := func() bool { return cpufeat.HasDotProd }
	tiles := i8TileShapes()
	return []kernreg.Adapter{
		{
			Symbol: "dotI8NEON",
			// n a multiple of 16, n/16 steps checked before the loop.
			Lengths: upTo(16, 160, 1008, 1024, 1040),
			Call: func(p *kernreg.Placer, n int) any {
				a, b := kernreg.Put(p, "a", seqI8(n, 1)), kernreg.Put(p, "b", seqI8(n, 2))
				return dotI8NEON(ptr(a), ptr(b), n)
			},
		},
		{
			Symbol: "i8GroupDots32SDOT", Needs: dotProd,
			// n is nBlocks of 256 elements; dotI8Scaled32 passes 1 to i8GroupChunk/8.
			Lengths: upTo(1, 9, 17, 32),
			Call: func(p *kernreg.Placer, nb int) any {
				a, b := kernreg.Put(p, "a", seqI8(256*nb, 1)), kernreg.Put(p, "b", seqI8(256*nb, 2))
				out := kernreg.Put(p, "out", make([]int32, 8*nb))
				i8GroupDots32SDOT(ptr(a), ptr(b), nb, ptr(out))
				return out
			},
		},
		{
			Symbol: "i8Tile4x2SDOT", Needs: dotProd,
			// n is nG, the count of 32-element groups; w8a8GroupedSpan passes K/32.
			Lengths: upTo(1, 9, 17, 96, 257),
			Call: func(p *kernreg.Placer, nG int) any {
				w0 := kernreg.Put(p, "w0", seqI8(32*nG, 1))
				w1 := kernreg.Put(p, "w1", seqI8(32*nG, 2))
				aq := kernreg.Put(p, "aq", seqI8(4*32*nG, 3))
				aS := kernreg.Put(p, "aS", seqF32(4*nG, 4))
				acc := kernreg.Put(p, "acc", make([]float32, 8))
				i8Tile4x2SDOT(ptr(w0), ptr(w1), ptr(aq), ptr(aS), ptr(acc), nG)
				return acc
			},
		},
		{
			Symbol: "interleave4RowsNEON",
			// n is n16, the 16-byte steps per row; act32Interleave passes K/16 with the rows K apart.
			Lengths: upTo(1, 9, 17, 192),
			Call: func(p *kernreg.Placer, n16 int) any {
				src := kernreg.Put(p, "src", seqI8(4*16*n16, 1))
				dst := kernreg.Put(p, "dst", make([]int8, 4*16*n16))
				interleave4RowsNEON(ptr(dst), ptr(src), 16*n16, n16)
				return dst
			},
		},
		{
			Symbol: "dotI8SDOT", Needs: dotProd,
			// n a multiple of 16: 64-byte blocks, then 16-byte steps.
			Lengths: upTo(16, 272, 1008, 1024, 1040),
			Call: func(p *kernreg.Placer, n int) any {
				a, b := kernreg.Put(p, "a", seqI8(n, 1)), kernreg.Put(p, "b", seqI8(n, 2))
				return dotI8SDOT(ptr(a), ptr(b), n)
			},
		},
		{
			Symbol: "dotI8Tile4x4", Needs: dotProd,
			// n indexes i8TileShapes, each used as both strides; the loop runs at least
			// once, so n >= 16 (w8a8TileRect requires K >= 16).
			Lengths: indexes(len(tiles)),
			Call: func(p *kernreg.Placer, i int) any {
				s := tiles[i]
				act := kernreg.Put(p, "act", seqI8(3*s.stride+s.n, 1))
				w := kernreg.Put(p, "w", seqI8(3*s.stride+s.n, 2))
				dst := kernreg.Put(p, "dst", make([]int32, 16))
				dotI8Tile4x4(ptr(act), s.stride, ptr(w), s.stride, ptr(dst), s.n)
				return dst
			},
		},
	}
}
