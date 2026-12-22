//go:build amd64

package linalg

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
	"github.com/townsendmerino/aikit/v2/internal/ggmltab"
	"github.com/townsendmerino/aikit/v2/internal/kernreg"
)

func ggmlnativeAdapters() []kernreg.Adapter {
	avx2 := func() bool { return cpufeat.HasAVX2 }
	avx2f16 := func() bool { return cpufeat.HasAVX2 && cpufeat.HasF16C }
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
			Symbol: "dotLanes8AVX2", Needs: avx2,
			Lengths: upTo(8, 64, 256, 1152),
			Call: func(p *kernreg.Placer, n int) any {
				w := kernreg.Put(p, "w", seqF32(n, 1))
				a := kernreg.Put(p, "a", seqF32(n, 2))
				return dotLanes8AVX2(ptr(w), ptr(a), n)
			},
		},
		{
			Symbol: "dotIQ2SAVX2", Needs: avx2f16, Lengths: blkCounts,
			Call: func(p *kernreg.Placer, nblk int) any {
				raw := kernreg.Put(p, "raw", makeRaw(KindIQ2S, nblk))
				a := kernreg.Put(p, "a", seqF32(nblk*256, 3))
				return dotIQ2SAVX2(ptr(raw), ptr(a), nblk, &ggmltab.IQ2SGrid[0])
			},
		},
		{
			Symbol: "dotIQ2XXSAVX2", Needs: avx2f16, Lengths: blkCounts,
			Call: func(p *kernreg.Placer, nblk int) any {
				raw := kernreg.Put(p, "raw", makeRaw(KindIQ2XXS, nblk))
				a := kernreg.Put(p, "a", seqF32(nblk*256, 4))
				return dotIQ2XXSAVX2(ptr(raw), ptr(a), nblk, &ggmltab.IQ2XXSGrid[0], &ggmltab.KSignsIQ2XS[0])
			},
		},
		{
			Symbol: "dotIQ2XSAVX2", Needs: avx2f16, Lengths: blkCounts,
			Call: func(p *kernreg.Placer, nblk int) any {
				raw := kernreg.Put(p, "raw", makeRaw(KindIQ2XS, nblk))
				a := kernreg.Put(p, "a", seqF32(nblk*256, 5))
				return dotIQ2XSAVX2(ptr(raw), ptr(a), nblk, &ggmltab.IQ2XSGrid[0], &ggmltab.KSignsIQ2XS[0])
			},
		},
		{
			Symbol: "dotIQ1SAVX2", Needs: avx2f16, Lengths: blkCounts,
			Call: func(p *kernreg.Placer, nblk int) any {
				raw := kernreg.Put(p, "raw", makeRaw(KindIQ1S, nblk))
				a := kernreg.Put(p, "a", seqF32(nblk*256, 6))
				return dotIQ1SAVX2(ptr(raw), ptr(a), nblk, &ggmltab.IQ1SGrid[0])
			},
		},
		{
			Symbol: "dotIQ1MAVX2", Needs: avx2f16, Lengths: blkCounts,
			Call: func(p *kernreg.Placer, nblk int) any {
				raw := kernreg.Put(p, "raw", makeRaw(KindIQ1M, nblk))
				a := kernreg.Put(p, "a", seqF32(nblk*256, 10))
				return dotIQ1MAVX2(ptr(raw), ptr(a), nblk, &ggmltab.IQ1SGrid[0])
			},
		},
		{
			Symbol: "dotIQ3XXSAVX2", Needs: avx2f16, Lengths: blkCounts,
			Call: func(p *kernreg.Placer, nblk int) any {
				raw := kernreg.Put(p, "raw", makeRaw(KindIQ3XXS, nblk))
				a := kernreg.Put(p, "a", seqF32(nblk*256, 11))
				return dotIQ3XXSAVX2(ptr(raw), ptr(a), nblk, &ggmltab.IQ3XXSGrid[0], &ggmltab.KSignsIQ2XS[0])
			},
		},
		{
			Symbol: "dotIQ3SAVX2", Needs: avx2f16, Lengths: blkCounts,
			Call: func(p *kernreg.Placer, nblk int) any {
				raw := kernreg.Put(p, "raw", makeRaw(KindIQ3S, nblk))
				a := kernreg.Put(p, "a", seqF32(nblk*256, 12))
				return dotIQ3SAVX2(ptr(raw), ptr(a), nblk, &ggmltab.IQ3SGrid[0])
			},
		},
		{
			Symbol: "dotIQ4NLAVX2", Needs: avx2f16, Lengths: blkCounts,
			Call: func(p *kernreg.Placer, nblk int) any {
				raw := kernreg.Put(p, "raw", makeRaw(KindIQ4NL, nblk))
				a := kernreg.Put(p, "a", seqF32(nblk*32, 13))
				return dotIQ4NLAVX2(ptr(raw), ptr(a), nblk, &ggmltab.KValuesIQ4NL[0])
			},
		},
		{
			Symbol: "dotIQ4XSAVX2", Needs: avx2f16, Lengths: blkCounts,
			Call: func(p *kernreg.Placer, nblk int) any {
				raw := kernreg.Put(p, "raw", makeRaw(KindIQ4XS, nblk))
				a := kernreg.Put(p, "a", seqF32(nblk*256, 14))
				return dotIQ4XSAVX2(ptr(raw), ptr(a), nblk, &ggmltab.KValuesIQ4NL[0])
			},
		},
		{
			Symbol: "dotNVFP4AVX2", Needs: avx2, Lengths: blkCounts,
			Call: func(p *kernreg.Placer, nblk int) any {
				raw := kernreg.Put(p, "raw", makeRaw(KindNVFP4, nblk))
				a := kernreg.Put(p, "a", seqF32(nblk*64, 7))
				return dotNVFP4AVX2(ptr(raw), ptr(a), nblk, &ggmltab.E2M1Doubled[0], &ggmltab.UE4M3HalfTab[0])
			},
		},
		{
			Symbol: "dotMXFP4AVX2", Needs: avx2, Lengths: blkCounts,
			Call: func(p *kernreg.Placer, nblk int) any {
				raw := kernreg.Put(p, "raw", makeRaw(KindMXFP4, nblk))
				a := kernreg.Put(p, "a", seqF32(nblk*32, 8))
				return dotMXFP4AVX2(ptr(raw), ptr(a), nblk, &ggmltab.E2M1Doubled[0], &ggmltab.E8M0HalfTab[0])
			},
		},
		{
			Symbol: "dotQ2_0AVX2", Needs: avx2f16, Lengths: blkCounts,
			Call: func(p *kernreg.Placer, nblk int) any {
				raw := kernreg.Put(p, "raw", makeRaw(KindQ2_0, nblk))
				a := kernreg.Put(p, "a", seqF32(nblk*64, 9))
				return dotQ2_0AVX2(ptr(raw), ptr(a), nblk, &q2_0Values[0])
			},
		},
	}
}

// TestGGMLNative_forcedFallbackBitIdentical verifies that disabling F16C or AVX2 routes every f16-scaled native kind
// (and every native kind when AVX2 is off) through the scalar fallback bit-identically to matmulGGMLScalarRef.
func TestGGMLNative_forcedFallbackBitIdentical(t *testing.T) {
	savedAVX2, savedF16C := cpufeat.HasAVX2, cpufeat.HasF16C
	defer func() {
		cpufeat.HasAVX2 = savedAVX2
		cpufeat.HasF16C = savedF16C
	}()
	rng := rand.New(rand.NewPCG(73, 89))
	for _, tc := range []struct {
		name string
		avx2 bool
		f16c bool
	}{
		{"noF16C", savedAVX2, false},
		{"noAVX2", false, false},
	} {
		cpufeat.HasAVX2 = tc.avx2
		cpufeat.HasF16C = tc.f16c
		for i := range ggmlFormats {
			f := &ggmlFormats[i]
			wantSIMD := tc.avx2 && (tc.f16c || f.kind == KindMXFP4 || f.kind == KindNVFP4)
			if got := ggmlHasDotSpan(f.code); got != wantSIMD {
				t.Fatalf("%s %s: ggmlHasDotSpan = %v, want %v", tc.name, f.kind, got, wantSIMD)
			}
			const N, bpr = 3, 2
			K := bpr * f.blockElems
			raw := randomGGMLBlocks(f, N*bpr, rng)
			w, err := WrapGGML(f.kind, raw, N, K, 0.5)
			if err != nil {
				t.Fatalf("%s %s: %v", tc.name, f.kind, err)
			}
			a := make([]float32, K)
			for j := range a {
				a[j] = float32(rng.NormFloat64())
			}
			want := make([]float32, N)
			matmulGGMLScalarRef(f, a, raw, want, 1, K, N, 0.5)
			got := make([]float32, N)
			var ws Workspace
			w.MatmulBTInto(&ws, a, got, 1)
			for j := range got {
				if math.Float32bits(got[j]) != math.Float32bits(want[j]) {
					t.Fatalf("%s %s dst[%d] = %v (%#08x), want %v (%#08x)",
						tc.name, f.kind, j, got[j], math.Float32bits(got[j]), want[j], math.Float32bits(want[j]))
				}
			}
		}
	}
}
