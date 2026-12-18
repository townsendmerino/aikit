package linalg

import (
	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
	"github.com/townsendmerino/aikit/v2/internal/kernreg"
)

func q8_0Adapters() []kernreg.Adapter {
	return []kernreg.Adapter{
		{
			Symbol:  "dotQ8_0AVX2",
			Needs:   func() bool { return cpufeat.HasQ4KAVX2 },
			Lengths: upTo(1, 17, 32, 33, 64, 65),
			Call: func(p *kernreg.Placer, nG int) any {
				row := kernreg.Put(p, "row", q8_0FiniteRow(nG))
				aq := kernreg.Put(p, "aq", seqI8(nG*q8_0BlockElems, 2))
				aS := kernreg.Put(p, "aS", seqF32(nG, 3))
				return dotQ8_0AVX2(ptr(row), ptr(aq), ptr(aS), nG)
			},
		},
		{
			Symbol:  "q8_0Tile4AVX2",
			Needs:   func() bool { return cpufeat.HasQ4KAVX2 },
			Lengths: upTo(1, 17, 32, 33, 64, 65),
			Call: func(p *kernreg.Placer, nG int) any {
				K := nG * q8_0BlockElems
				row := kernreg.Put(p, "row", q8_0FiniteRow(nG))
				aq := kernreg.Put(p, "aq", seqI8(4*K, 2))
				aS := kernreg.Put(p, "aS", seqF32(4*nG, 3))
				out := kernreg.Put(p, "out", make([]float32, 4))
				q8_0Tile4AVX2(ptr(row), ptr(aq), K, ptr(aS), nG, ptr(out))
				return out
			},
		},
		{
			Symbol:  "q8_0Cols4AVX2",
			Needs:   func() bool { return cpufeat.HasQ4KAVX2 },
			Lengths: upTo(1, 17, 32, 33, 64, 65),
			Call: func(p *kernreg.Placer, nG int) any {
				rows := kernreg.Put(p, "rows", q8_0FiniteRow(4*nG))
				aq := kernreg.Put(p, "aq", seqI8(nG*q8_0BlockElems, 2))
				aS := kernreg.Put(p, "aS", seqF32(nG, 3))
				out := kernreg.Put(p, "out", make([]float32, 4))
				q8_0Cols4AVX2(ptr(rows), Q8_0RowBytes(nG*q8_0BlockElems), ptr(aq), ptr(aS), nG, ptr(out))
				return out
			},
		},
	}
}
