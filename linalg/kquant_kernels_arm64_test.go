package linalg

import (
	"github.com/townsendmerino/aikit/internal/cpufeat"
	"github.com/townsendmerino/aikit/internal/kernreg"
)

func kquantAdapters() []kernreg.Adapter {
	dp := func() bool { return cpufeat.HasDotProd }
	// n is nSB, the count of super-blocks; the dispatchers pass nSB >= 1 and at most q4kDotChunk.
	sb := upTo(1, 9, 16, 17, 32)
	// intDots places nSB super-blocks of blockB bytes and their 256 activations each, and an out of per-block int32s; the
	// integer kernels read no f16 field, so the block bytes are any pattern.
	intDots := func(p *kernreg.Placer, nSB, blockB, outPer int) ([]byte, []int8, []int32) {
		row := kernreg.Put(p, "row", seqBytes(nSB*blockB, 1))
		aq := kernreg.Put(p, "aq", seqI8(nSB*qkK, 2))
		out := kernreg.Put(p, "out", make([]int32, nSB*outPer))
		return row, aq, out
	}
	return []kernreg.Adapter{
		{
			Symbol: "q4kIntDotsSDOT", Needs: dp, Lengths: sb,
			Call: func(p *kernreg.Placer, nSB int) any {
				row, aq, out := intDots(p, nSB, q4kBlockB, 8)
				q4kIntDotsSDOT(ptr(row), ptr(aq), nSB, ptr(out))
				return out
			},
		},
		{
			Symbol: "q5kIntDotsSDOT", Needs: dp, Lengths: sb,
			Call: func(p *kernreg.Placer, nSB int) any {
				row, aq, out := intDots(p, nSB, q5kBlockB, 8)
				q5kIntDotsSDOT(ptr(row), ptr(aq), nSB, ptr(out))
				return out
			},
		},
		{
			Symbol: "q6kIntDotsSDOT", Needs: dp, Lengths: sb,
			Call: func(p *kernreg.Placer, nSB int) any {
				row, aq, out := intDots(p, nSB, q6kBlockB, 16)
				q6kIntDotsSDOT(ptr(row), ptr(aq), nSB, ptr(out))
				return out
			},
		},
		{
			Symbol: "dotPartials16SDOT", Needs: func() bool { return cpufeat.HasDotProd },
			// n is nsub, the count of 16-element sub-blocks; one SDOT each, no unroll.
			// The dispatcher passes nsub ≥ 1 (the kernel also returns at once on 0).
			Lengths: upTo(1, 18, 32, 33, 128, 129),
			Call: func(p *kernreg.Placer, nsub int) any {
				codes := kernreg.Put(p, "codes", seqI8(16*nsub, 1))
				qs := kernreg.Put(p, "qs", seqI8(16*nsub, 2))
				out := kernreg.Put(p, "out", make([]int32, nsub))
				dotPartials16SDOT(ptr(codes), ptr(qs), nsub, ptr(out))
				return out
			},
		},
	}
}

// seqBytes is n bytes of a deterministic pattern seeded by seed.
func seqBytes(n, seed int) []byte {
	b := make([]byte, n)
	for i := range b {
		b[i] = byte(i*131 + seed*29 + 7)
	}
	return b
}
