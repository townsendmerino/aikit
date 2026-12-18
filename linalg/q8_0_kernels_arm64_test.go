//go:build arm64

package linalg

import (
	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
	"github.com/townsendmerino/aikit/v2/internal/kernreg"
)

func q8_0Adapters() []kernreg.Adapter {
	return []kernreg.Adapter{
		{
			Symbol:  "dotQ8_0SDOT",
			Needs:   func() bool { return cpufeat.HasDotProd },
			Lengths: upTo(1, 17, 32, 33, 64, 65),
			Call: func(p *kernreg.Placer, nG int) any {
				row := kernreg.Put(p, "row", q8_0FiniteRow(nG))
				aq := kernreg.Put(p, "aq", seqI8(nG*q8_0BlockElems, 2))
				aS := kernreg.Put(p, "aS", seqF32(nG, 3))
				return dotQ8_0SDOT(ptr(row), ptr(aq), ptr(aS), nG)
			},
		},
		{
			Symbol:  "q8_0Tile4x1SDOT",
			Needs:   func() bool { return cpufeat.HasDotProd },
			Lengths: upTo(1, 17, 32, 33, 64, 65),
			Call: func(p *kernreg.Placer, nG int) any {
				K := nG * q8_0BlockElems
				row := kernreg.Put(p, "row", q8_0FiniteRow(nG))
				aq := kernreg.Put(p, "aq", seqI8(4*K, 2))
				aS := kernreg.Put(p, "aS", seqF32(4*nG, 3))
				out := kernreg.Put(p, "out", make([]float32, 4))
				q8_0Tile4x1SDOT(ptr(row), ptr(aq), K, ptr(aS), nG, nG, ptr(out))
				return out
			},
		},
	}
}

// q8_0FiniteRow is seqBytes' pattern as nG Q8_0 blocks whose f16 scale d is finite.
func q8_0FiniteRow(nG int) []byte {
	row := seqBytes(nG*q8_0BlockBytes, 1)
	for g := range nG {
		row[g*q8_0BlockBytes+1] &^= 0x40
	}
	return row
}
