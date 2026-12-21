package linalg

import (
	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
	"github.com/townsendmerino/aikit/v2/internal/kernreg"
)

func kquantAdapters() []kernreg.Adapter {
	return []kernreg.Adapter{
		{
			Symbol: "q4kIntDotsSDOT", Needs: func() bool { return cpufeat.HasDotProd },
			// n is nSB, the count of super-blocks; dotQ4K passes 1 to q4kDotChunk. The kernel reads no f16 field, so the
			// block bytes are any pattern.
			Lengths: upTo(1, 9, 16, 17, 32),
			Call: func(p *kernreg.Placer, nSB int) any {
				row := kernreg.Put(p, "row", seqBytes(nSB*q4kBlockB, 1))
				aq := kernreg.Put(p, "aq", seqI8(nSB*qkK, 2))
				out := kernreg.Put(p, "out", make([]int32, 8*nSB))
				q4kIntDotsSDOT(ptr(row), ptr(aq), nSB, ptr(out))
				return out
			},
		},
		{
			Symbol: "q4kDot4RowsSDOT", Needs: func() bool { return cpufeat.HasDotProd },
			// n is nSB, the super-blocks of a row; q4kDot4Cols passes K/256, so any count from 1.
			Lengths: upTo(1, 9, 16, 17, 32, 33),
			Call: func(p *kernreg.Placer, nSB int) any {
				w := kernreg.Put(p, "w", q4kFiniteRow(4*nSB))
				aq := kernreg.Put(p, "aq", seqI8(nSB*qkK, 2))
				aS := kernreg.Put(p, "aS", seqF32(8*nSB, 3))
				sums := kernreg.Put(p, "sums", seqI32(8*nSB, 4))
				out := kernreg.Put(p, "out", make([]float32, 4))
				q4kDot4RowsSDOT(ptr(w), nSB*q4kBlockB, ptr(aq), ptr(aS), ptr(sums), ptr(out), nSB)
				return out
			},
		},
		{
			Symbol: "q4kRowConstsNEON",
			// n is nSB; q4kTileSpan passes 1 to q4kDotChunk.
			Lengths: upTo(1, 9, 16, 17, 32),
			Call: func(p *kernreg.Placer, nSB int) any {
				row := kernreg.Put(p, "row", q4kFiniteRow(nSB))
				out := kernreg.Put(p, "out", make([]float32, 16*nSB))
				q4kRowConstsNEON(ptr(row), ptr(out), nSB)
				return out
			},
		},
		{
			Symbol: "q4kTile4x2SDOT", Needs: func() bool { return cpufeat.HasDotProd },
			// n is nSB; q4kTileSpan passes 1 to q4kDotChunk.
			Lengths: upTo(1, 9, 16, 17, 32),
			Call: func(p *kernreg.Placer, nSB int) any {
				w0 := kernreg.Put(p, "w0", seqBytes(nSB*q4kBlockB, 1))
				w1 := kernreg.Put(p, "w1", seqBytes(nSB*q4kBlockB, 2))
				aq := kernreg.Put(p, "aq", seqI8(4*nSB*qkK, 3))
				aS := kernreg.Put(p, "aS", seqF32(32*nSB, 4))
				sumf := kernreg.Put(p, "sumf", seqF32(32*nSB, 5))
				c0 := kernreg.Put(p, "c0", seqF32(16*nSB, 6))
				c1 := kernreg.Put(p, "c1", seqF32(16*nSB, 7))
				acc := kernreg.Put(p, "acc", make([]float32, 8))
				q4kTile4x2SDOT(ptr(w0), ptr(w1), ptr(aq), ptr(aS), ptr(sumf), ptr(c0), ptr(c1), ptr(acc), nSB)
				return acc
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
		{
			Symbol: "q5kIntDotsSDOT", Needs: func() bool { return cpufeat.HasDotProd },
			Lengths: upTo(1, 9, 16, 17, 32),
			Call: func(p *kernreg.Placer, nSB int) any {
				row := kernreg.Put(p, "row", seqBytes(nSB*q5kBlockB, 1))
				aq := kernreg.Put(p, "aq", seqI8(nSB*qkK, 2))
				out := kernreg.Put(p, "out", make([]int32, 8*nSB))
				q5kIntDotsSDOT(ptr(row), ptr(aq), nSB, ptr(out))
				return out
			},
		},
		{
			Symbol: "q6kIntDotsSDOT", Needs: func() bool { return cpufeat.HasDotProd },
			Lengths: upTo(1, 9, 16, 17, 32),
			Call: func(p *kernreg.Placer, nSB int) any {
				row := kernreg.Put(p, "row", seqBytes(nSB*q6kBlockB, 1))
				aq := kernreg.Put(p, "aq", seqI8(nSB*qkK, 2))
				out := kernreg.Put(p, "out", make([]int32, 16*nSB))
				q6kIntDotsSDOT(ptr(row), ptr(aq), nSB, ptr(out))
				return out
			},
		},
		{
			Symbol: "q5kDot4RowsSDOT", Needs: func() bool { return cpufeat.HasDotProd },
			Lengths: upTo(1, 9, 16, 17, 32, 33),
			Call: func(p *kernreg.Placer, nSB int) any {
				w := kernreg.Put(p, "w", q5kFiniteRow(4*nSB))
				aq := kernreg.Put(p, "aq", seqI8(nSB*qkK, 2))
				aS := kernreg.Put(p, "aS", seqF32(8*nSB, 3))
				sums := kernreg.Put(p, "sums", seqI32(8*nSB, 4))
				out := kernreg.Put(p, "out", make([]float32, 4))
				q5kDot4RowsSDOT(ptr(w), nSB*q5kBlockB, ptr(aq), ptr(aS), ptr(sums), ptr(out), nSB)
				return out
			},
		},
		{
			Symbol: "q6kDot4RowsSDOT", Needs: func() bool { return cpufeat.HasDotProd },
			Lengths: upTo(1, 9, 16, 17, 32, 33),
			Call: func(p *kernreg.Placer, nSB int) any {
				w := kernreg.Put(p, "w", q6kFiniteRow(4*nSB))
				aq := kernreg.Put(p, "aq", seqI8(nSB*qkK, 2))
				aS := kernreg.Put(p, "aS", seqF32(8*nSB, 3))
				out := kernreg.Put(p, "out", make([]float32, 4))
				q6kDot4RowsSDOT(ptr(w), nSB*q6kBlockB, ptr(aq), ptr(aS), ptr(out), nSB)
				return out
			},
		},
		{
			Symbol:  "q5kRowConstsNEON",
			Lengths: upTo(1, 9, 16, 17, 32),
			Call: func(p *kernreg.Placer, nSB int) any {
				row := kernreg.Put(p, "row", q5kFiniteRow(nSB))
				out := kernreg.Put(p, "out", make([]float32, 16*nSB))
				q5kRowConstsNEON(ptr(row), ptr(out), nSB)
				return out
			},
		},
		{
			Symbol: "q5kTile4x2SDOT", Needs: func() bool { return cpufeat.HasDotProd },
			Lengths: upTo(1, 9, 16, 17, 32),
			Call: func(p *kernreg.Placer, nSB int) any {
				w0 := kernreg.Put(p, "w0", seqBytes(nSB*q5kBlockB, 1))
				w1 := kernreg.Put(p, "w1", seqBytes(nSB*q5kBlockB, 2))
				aq := kernreg.Put(p, "aq", seqI8(4*nSB*qkK, 3))
				aS := kernreg.Put(p, "aS", seqF32(32*nSB, 4))
				sumf := kernreg.Put(p, "sumf", seqF32(32*nSB, 5))
				c0 := kernreg.Put(p, "c0", seqF32(16*nSB, 6))
				c1 := kernreg.Put(p, "c1", seqF32(16*nSB, 7))
				acc := kernreg.Put(p, "acc", make([]float32, 8))
				q5kTile4x2SDOT(ptr(w0), ptr(w1), ptr(aq), ptr(aS), ptr(sumf), ptr(c0), ptr(c1), ptr(acc), nSB)
				return acc
			},
		},
		{
			Symbol: "q6kTile4x2SDOT", Needs: func() bool { return cpufeat.HasDotProd },
			Lengths: upTo(1, 9, 16, 17, 32, 33),
			Call: func(p *kernreg.Placer, nSB int) any {
				w0 := kernreg.Put(p, "w0", q6kFiniteRow(nSB))
				w1 := kernreg.Put(p, "w1", q6kFiniteRow(nSB))
				aq := kernreg.Put(p, "aq", seqI8(4*nSB*qkK, 3))
				aS := kernreg.Put(p, "aS", seqF32(32*nSB, 4))
				acc := kernreg.Put(p, "acc", make([]float32, 8))
				q6kTile4x2SDOT(ptr(w0), ptr(w1), ptr(aq), ptr(aS), ptr(acc), nSB)
				return acc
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

// q4kFiniteRow is seqBytes' pattern as nSB Q4_K super-blocks whose d and dmin are finite half floats.
func q4kFiniteRow(nSB int) []byte {
	row := seqBytes(nSB*q4kBlockB, 1)
	for b := range nSB {
		row[b*q4kBlockB+1] &^= 0x40
		row[b*q4kBlockB+3] &^= 0x40
	}
	return row
}

// q5kFiniteRow is seqBytes' pattern as nSB Q5_K super-blocks whose d and dmin are finite half floats.
func q5kFiniteRow(nSB int) []byte {
	row := seqBytes(nSB*q5kBlockB, 1)
	for b := range nSB {
		row[b*q5kBlockB+1] &^= 0x40
		row[b*q5kBlockB+3] &^= 0x40
	}
	return row
}

// q6kFiniteRow is seqBytes' pattern as nSB Q6_K super-blocks whose d (+208..+210) is a finite half float.
func q6kFiniteRow(nSB int) []byte {
	row := seqBytes(nSB*q6kBlockB, 1)
	for b := range nSB {
		row[b*q6kBlockB+209] &^= 0x40
	}
	return row
}

// seqI32 is n int32s of a deterministic pattern seeded by seed, small enough to sum like a group's activations.
func seqI32(n, seed int) []int32 {
	s := make([]int32, n)
	for i := range s {
		s[i] = int32((i*37+seed*11)%2001 - 1000)
	}
	return s
}
