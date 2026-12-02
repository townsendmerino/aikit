package attn

import (
	"github.com/townsendmerino/aikit/internal/cpufeat"
	"github.com/townsendmerino/aikit/internal/kernreg"
)

func attnAdapters() []kernreg.Adapter {
	avx2 := func() bool { return cpufeat.HasAVX2 }
	f16 := func() bool { return cpufeat.HasAVX2 && cpufeat.HasF16C }
	av := avShapes(32)
	qk4 := qkShapes(5)
	qk16 := qkShapes(3)
	avCall := func(s avShape, p *kernreg.Placer, f16 bool) any {
		scores := kernreg.Put(p, "scores["+s.String()+"]", seqF32(s.nKeys, 1))
		dst := kernreg.Put(p, "dst", make([]float32, 32))
		n := rowsLen(s.nKeys, 32, s.stride)
		if f16 {
			vals := kernreg.Put(p, "vals["+s.String()+"]", seqF16(n, 2))
			avAcc64AVX32F16(ptr(scores), ptr(vals), s.nKeys, 2*s.stride, ptr(dst))
		} else {
			vals := kernreg.Put(p, "vals["+s.String()+"]", seqF32(n, 2))
			avAcc64AVX32(ptr(scores), ptr(vals), s.nKeys, 4*s.stride, ptr(dst))
		}
		return dst
	}
	// keys is the keys per block: 4 or 16.
	qkCall := func(s qkShape, keys int, p *kernreg.Placer, f16 bool) any {
		q := kernreg.Put(p, "q["+s.String()+"]", seqF32(4*s.k4, 1))
		dst := kernreg.Put(p, "dst", make([]float32, keys*s.blocks))
		n := rowsLen(keys*s.blocks, 4*s.k4, s.stride)
		switch {
		case f16 && keys == 4:
			rows := kernreg.Put(p, "rows["+s.String()+"]", seqF16(n, 2))
			qkAcc64AVX4F16(ptr(q), ptr(rows), 2*s.stride, s.k4, s.blocks, ptr(dst))
		case f16:
			rows := kernreg.Put(p, "rows["+s.String()+"]", seqF16(n, 2))
			qkAcc64AVX16F16(ptr(q), ptr(rows), 2*s.stride, s.k4, s.blocks, ptr(dst))
		case keys == 4:
			rows := kernreg.Put(p, "rows["+s.String()+"]", seqF32(n, 2))
			qkAcc64AVX4(ptr(q), ptr(rows), 4*s.stride, s.k4, s.blocks, ptr(dst))
		default:
			rows := kernreg.Put(p, "rows["+s.String()+"]", seqF32(n, 2))
			qkAcc64AVX16(ptr(q), ptr(rows), 4*s.stride, s.k4, s.blocks, ptr(dst))
		}
		return dst
	}
	// Key-tile shapes: k dims, n32 groups of two tiles, tiles k·16 + gap floats apart.
	type tiledShape struct{ k, n32, gap int }
	var tiled []tiledShape
	for _, k := range []int{1, 2, 4, 5, 8} {
		for _, n32 := range []int{1, 2, 3} {
			for _, gap := range []int{0, 1, 16} {
				tiled = append(tiled, tiledShape{k, n32, gap})
			}
		}
	}
	tiledCall := func(s tiledShape, p *kernreg.Placer) any {
		qw := kernreg.Put(p, "qw", make([]float64, s.k))
		for i := range qw {
			qw[i] = float64(i + 1)
		}
		ts := 16*s.k + s.gap
		tiles := kernreg.Put(p, "tiles", seqF32((2*s.n32-1)*ts+16*s.k, 2))
		dst := kernreg.Put(p, "dst", make([]float32, 32*s.n32))
		qkAcc64AVX32Tiled(&qw[0], ptr(tiles), s.k, s.n32, 4*ts, ptr(dst))
		return dst
	}
	return []kernreg.Adapter{
		{Symbol: "qkAcc64AVX32Tiled", Needs: avx2, Lengths: shapeIndices(len(tiled)),
			Call: func(p *kernreg.Placer, i int) any { return tiledCall(tiled[i], p) }},
		{Symbol: "softmaxExpAVX2", Needs: avx2, Lengths: []int{1, 2, 3, 5, 8},
			Call: func(p *kernreg.Placer, n4 int) any {
				row := kernreg.Put(p, "row", seqF32(4*n4, 3))
				for i := range row {
					row[i] = -row[i]
				}
				done, sum, declined := softmaxExpAVX2(ptr(row), n4, 0, 0)
				return []any{row, done, sum, declined}
			}},
		{Symbol: "avAcc64AVX32", Needs: avx2, Lengths: shapeIndices(len(av)),
			Call: func(p *kernreg.Placer, i int) any { return avCall(av[i], p, false) }},
		{Symbol: "avAcc64AVX32F16", Needs: f16, Lengths: shapeIndices(len(av)),
			Call: func(p *kernreg.Placer, i int) any { return avCall(av[i], p, true) }},
		{Symbol: "qkAcc64AVX4", Needs: avx2, Lengths: shapeIndices(len(qk4)),
			Call: func(p *kernreg.Placer, i int) any { return qkCall(qk4[i], 4, p, false) }},
		{Symbol: "qkAcc64AVX4F16", Needs: f16, Lengths: shapeIndices(len(qk4)),
			Call: func(p *kernreg.Placer, i int) any { return qkCall(qk4[i], 4, p, true) }},
		{Symbol: "qkAcc64AVX16", Needs: avx2, Lengths: shapeIndices(len(qk16)),
			Call: func(p *kernreg.Placer, i int) any { return qkCall(qk16[i], 16, p, false) }},
		{Symbol: "qkAcc64AVX16F16", Needs: f16, Lengths: shapeIndices(len(qk16)),
			Call: func(p *kernreg.Placer, i int) any { return qkCall(qk16[i], 16, p, true) }},
	}
}
