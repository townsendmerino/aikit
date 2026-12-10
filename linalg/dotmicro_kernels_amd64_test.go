package linalg

import (
	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
	"github.com/townsendmerino/aikit/v2/internal/kernreg"
)

func dotmicroAdapters() []kernreg.Adapter {
	return []kernreg.Adapter{{
		Symbol: "dotFMA3x4", Needs: func() bool { return cpufeat.HasAVX2 },
		// n a multiple of 4: 8 floats per pass, then one 4-float step.
		Lengths: upTo(4, 72, 1020, 1024, 1028),
		Call: func(p *kernreg.Placer, n int) any {
			a0, a1, a2 := kernreg.Put(p, "a0", seqF32(n, 1)), kernreg.Put(p, "a1", seqF32(n, 2)), kernreg.Put(p, "a2", seqF32(n, 3))
			b0, b1 := kernreg.Put(p, "b0", seqF32(n, 4)), kernreg.Put(p, "b1", seqF32(n, 5))
			b2, b3 := kernreg.Put(p, "b2", seqF32(n, 6)), kernreg.Put(p, "b3", seqF32(n, 7))
			out := kernreg.Put(p, "out", make([]float32, 12))
			dotFMA3x4(ptr(a0), ptr(a1), ptr(a2), ptr(b0), ptr(b1), ptr(b2), ptr(b3), n, (*[12]float32)(out))
			return out
		},
	}, {
		Symbol: "dotFMA3x4Fold", Needs: func() bool { return cpufeat.HasAVX2 },
		// n is n4, the dot length in fours: 8 floats per pass, then one 4-float step. Three groups of b-rows, a row a
		// little longer than n, the last one ending at the guard; the a-rows and the dst rows likewise.
		Lengths: upTo(1, 18, 255, 256, 257),
		Call: func(p *kernreg.Placer, n4 int) any {
			const groups = 3
			n := 4 * n4
			stride, dstStride := n+3, 4*groups+5
			a := kernreg.Put(p, "a", seqF32(2*stride+n, 1))
			b := kernreg.Put(p, "b", seqF32((4*groups-1)*stride+n, 2))
			dst := kernreg.Put(p, "dst", seqF32(2*dstStride+4*groups, 3))
			dotFMA3x4Fold(ptr(a), stride*4, ptr(b), stride*4, n, groups, ptr(dst), dstStride*4)
			return dst
		},
	}}
}
