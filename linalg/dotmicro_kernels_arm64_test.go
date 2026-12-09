package linalg

import "github.com/townsendmerino/aikit/v2/internal/kernreg"

func dotmicroAdapters() []kernreg.Adapter {
	return []kernreg.Adapter{{
		Symbol: "dotNEON2x8",
		// n is n4, groups of 4 floats, one per step; 0 skips the loop.
		Lengths: upTo(1, 40, 255, 256, 257),
		Call: func(p *kernreg.Placer, n4 int) any {
			n := 4 * n4
			a0, a1 := kernreg.Put(p, "a0", seqF32(n, 1)), kernreg.Put(p, "a1", seqF32(n, 2))
			var b [8][]float32
			for r := range b {
				b[r] = kernreg.Put(p, "b"+string(rune('0'+r)), seqF32(n, r+3))
			}
			sums := kernreg.Put(p, "sums", make([]float32, 64))
			dotNEON2x8(ptr(a0), ptr(a1), ptr(b[0]), ptr(b[1]), ptr(b[2]), ptr(b[3]), ptr(b[4]), ptr(b[5]), ptr(b[6]), ptr(b[7]), n4, (*[64]float32)(sums))
			return sums
		},
	}, {
		Symbol: "dotNEON2x8Fold",
		// n is the dot length: the k-loop takes it four floats a step and the leftover loop one, so every n up to 40
		// reaches both; 0 skips both. Three groups of b-rows, a row a little longer than n, the last one ending at the guard.
		Lengths: upTo(1, 40, 255, 256, 257),
		Call: func(p *kernreg.Placer, n int) any {
			const groups = 3
			stride := n + 3
			a0, a1 := kernreg.Put(p, "a0", seqF32(n, 1)), kernreg.Put(p, "a1", seqF32(n, 2))
			b := kernreg.Put(p, "b", seqF32((8*groups-1)*stride+n, 3))
			dst0, dst1 := kernreg.Put(p, "dst0", seqF32(8*groups, 4)), kernreg.Put(p, "dst1", seqF32(8*groups, 5))
			dotNEON2x8Fold(ptr(a0), ptr(a1), ptr(b), stride*4, n, groups, ptr(dst0), ptr(dst1))
			return [2][]float32{dst0, dst1}
		},
	}}
}
