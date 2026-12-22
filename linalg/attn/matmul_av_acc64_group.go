package attn

import "github.com/townsendmerino/aikit/v2/linalg/internal/shape"

// MatmulAVAcc64Group computes dst[G,hd] = scores[G,nKeys] · V_head[nKeys,hd], f64-accumulated —
// G query heads sharing ONE kv head's V data (headOff/rowStride select the shared kv head), each
// with its own score row in scores.
//
// BIT-IDENTICAL to calling MatmulAVAcc64 once per head: every (head, dim) output is the same
// key-ascending f64 fold, whatever other outputs are computed in between.
// TestMatmulAVAcc64Group_matchesUngrouped is the check.
//
// G=6 and G=7 have their own kernels (amd64, arm64). Every other G is the G-row MatmulAVAcc64 call,
// which on amd64 takes the heads in fours and a last two (attn_acc64_rows_amd64.go) and elsewhere one
// at a time. That path widens every score once per call, so a caller that splits hd across workers
// should hand out 32 dims or more at a time. G=6 and G=7 widen nothing up front and run best on
// slices of 8 dims, their kernels' width.
//
// acc is caller-provided [G*hd]-float64 scratch (decode calls this hundreds of times per token).
//
// Output contract: overwrites dst; do not pre-zero. acc is scratch: its contents on entry are ignored, and only a
// prefix is used.
func MatmulAVAcc64Group(scores, vals, dst []float32, acc []float64, G, nKeys, hd, headOff, rowStride int) {
	checkMatmulAVAcc64Group(len(scores), len(vals), len(dst), len(acc), G, nKeys, hd, headOff, rowStride)
	d0 := avAcc64GroupBlocks(scores, vals, dst, G, nKeys, hd, headOff, rowStride)
	if d0 >= hd {
		return
	}
	if d0 == 0 {
		if G > 0 {
			MatmulAVAcc64(scores, vals, dst, acc[:hd], G, nKeys, hd, headOff, rowStride)
		}
		return
	}
	span := hd - d0
	for g := range G {
		MatmulAVAcc64(scores[g*nKeys:(g+1)*nKeys], vals, dst[g*hd+d0:g*hd+hd], acc[:span], 1, nKeys, span, headOff+d0, rowStride)
	}
}

func checkMatmulAVAcc64Group(scoresLen, valsLen, dstLen, accLen, G, nKeys, hd, headOff, rowStride int) {
	if G < 0 || nKeys < 0 || hd < 0 || headOff < 0 || rowStride < hd {
		panic("linalg: MatmulAVAcc64Group invalid shape")
	}
	shape.RequireExactLen("MatmulAVAcc64Group", "scores", scoresLen, shape.Mul(G, nKeys))
	shape.RequireExactLen("MatmulAVAcc64Group", "dst", dstLen, shape.Mul(G, hd))
	if accLen < G*hd {
		panic("linalg: MatmulAVAcc64Group acc scratch shorter than G*hd")
	}
	need := shape.Add(shape.Add(headOff, shape.Mul(max(0, nKeys-1), rowStride)), hd)
	if need < 0 || valsLen < need { // need < 0: the span overflows int
		panic("linalg: MatmulAVAcc64Group vals too short for the given shape/strides")
	}
}
