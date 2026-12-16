//go:build arm64

package linalg

import (
	"math/rand/v2"

	"github.com/townsendmerino/aikit/v2/internal/ggmltab"
	"github.com/townsendmerino/aikit/v2/internal/kernreg"
)

func ggmlnativeAdapters() []kernreg.Adapter {
	blkCounts := []int{0, 1, 2, 3, 5, 9}
	makeRaw := func(k Kind, nblk int) []byte {
		f := ggmlFormatOfKind(k)
		if nblk == 0 {
			return nil
		}
		return randomGGMLBlocks(f, nblk, rand.New(rand.NewPCG(uint64(f.code), uint64(nblk))))
	}
	return []kernreg.Adapter{
		{
			Symbol:  "dotLanes8NEON",
			Lengths: upTo(8, 64, 256, 1152),
			Call: func(p *kernreg.Placer, n int) any {
				w := kernreg.Put(p, "w", seqF32(n, 1))
				a := kernreg.Put(p, "a", seqF32(n, 2))
				return dotLanes8NEON(ptr(w), ptr(a), n)
			},
		},
		{
			Symbol: "dotIQ2SNEON", Lengths: blkCounts,
			Call: func(p *kernreg.Placer, nblk int) any {
				raw := kernreg.Put(p, "raw", makeRaw(KindIQ2S, nblk))
				a := kernreg.Put(p, "a", seqF32(nblk*256, 3))
				return dotIQ2SNEON(ptr(raw), ptr(a), nblk, &ggmltab.IQ2SGrid[0])
			},
		},
		{
			Symbol: "dotIQ2XXSNEON", Lengths: blkCounts,
			Call: func(p *kernreg.Placer, nblk int) any {
				raw := kernreg.Put(p, "raw", makeRaw(KindIQ2XXS, nblk))
				a := kernreg.Put(p, "a", seqF32(nblk*256, 4))
				return dotIQ2XXSNEON(ptr(raw), ptr(a), nblk, &ggmltab.IQ2XXSGrid[0], &ggmltab.KSignsIQ2XS[0])
			},
		},
		{
			Symbol: "dotIQ2XSNEON", Lengths: blkCounts,
			Call: func(p *kernreg.Placer, nblk int) any {
				raw := kernreg.Put(p, "raw", makeRaw(KindIQ2XS, nblk))
				a := kernreg.Put(p, "a", seqF32(nblk*256, 5))
				return dotIQ2XSNEON(ptr(raw), ptr(a), nblk, &ggmltab.IQ2XSGrid[0], &ggmltab.KSignsIQ2XS[0])
			},
		},
		{
			Symbol: "dotIQ1SNEON", Lengths: blkCounts,
			Call: func(p *kernreg.Placer, nblk int) any {
				raw := kernreg.Put(p, "raw", makeRaw(KindIQ1S, nblk))
				a := kernreg.Put(p, "a", seqF32(nblk*256, 6))
				return dotIQ1SNEON(ptr(raw), ptr(a), nblk, &ggmltab.IQ1SGrid[0])
			},
		},
		{
			Symbol: "dotNVFP4NEON", Lengths: blkCounts,
			Call: func(p *kernreg.Placer, nblk int) any {
				raw := kernreg.Put(p, "raw", makeRaw(KindNVFP4, nblk))
				a := kernreg.Put(p, "a", seqF32(nblk*64, 7))
				return dotNVFP4NEON(ptr(raw), ptr(a), nblk, &ggmltab.E2M1Doubled[0], &ggmltab.UE4M3HalfTab[0])
			},
		},
		{
			Symbol: "dotMXFP4NEON", Lengths: blkCounts,
			Call: func(p *kernreg.Placer, nblk int) any {
				raw := kernreg.Put(p, "raw", makeRaw(KindMXFP4, nblk))
				a := kernreg.Put(p, "a", seqF32(nblk*32, 8))
				return dotMXFP4NEON(ptr(raw), ptr(a), nblk, &ggmltab.E2M1Doubled[0], &ggmltab.E8M0HalfTab[0])
			},
		},
		{
			Symbol: "dotQ2_0NEON", Lengths: blkCounts,
			Call: func(p *kernreg.Placer, nblk int) any {
				raw := kernreg.Put(p, "raw", makeRaw(KindQ2_0, nblk))
				a := kernreg.Put(p, "a", seqF32(nblk*64, 9))
				return dotQ2_0NEON(ptr(raw), ptr(a), nblk, &q2_0Values[0])
			},
		},
	}
}
