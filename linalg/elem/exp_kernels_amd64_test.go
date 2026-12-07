package elem

import (
	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
	"github.com/townsendmerino/aikit/v2/internal/kernreg"
)

func expAdapters() []kernreg.Adapter {
	avx2 := func() bool { return cpufeat.HasAVX2 }
	// n a multiple of 8.
	return []kernreg.Adapter{
		unaryF32("expF32ContractAVX2", avx2, 8, expF32ContractAVX2),
		unaryF32("tanhF32ContractAVX2", avx2, 8, tanhF32ContractAVX2),
		unaryF32("erfF32ContractAVX2", avx2, 8, erfF32ContractAVX2),
		{
			Symbol: "swigluAcc64AVX2", Needs: avx2, Lengths: upTo(4, 48, 1020, 1024, 1028)[1:],
			Call: func(p *kernreg.Placer, n int) any {
				gate := kernreg.Put(p, "gate", seqF32(n, 1))
				up := kernreg.Put(p, "up", seqF32(n, 2))
				return []any{swigluAcc64AVX2(ptr(gate), ptr(up), n/4), gate}
			},
		},
	}
}
