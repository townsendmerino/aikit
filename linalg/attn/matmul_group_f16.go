package attn

// MatmulQKAcc64GroupF16 computes dst[G,N] = a[G,K] · bMat[N,K]ᵀ over a key cache of IEEE binary16 bits, f64-accumulated —
// G query heads sharing one KV head's K rows (bOff/rowStride select the shared KV head, same convention as MatmulQKAcc64F16).
// Bit-identical to calling MatmulQKAcc64F16 once per head g.
//
// Output contract: overwrites dst; do not pre-zero. Every score in the G×N block is written, one dot each.
func MatmulQKAcc64GroupF16(a []float32, bMat []uint16, dst []float32, G, K, N, bOff, rowStride int) {
	checkMatmulQKAcc64Group(len(a), len(bMat), len(dst), G, K, N, bOff, rowStride)
	j0 := qkAcc64GroupKeysF16(a, bMat, dst, G, K, N, bOff, rowStride)
	if j0 == 0 { // no kernel for this G: the G-row call, whose rows share their key loads where a kernel exists
		MatmulQKAcc64F16(a, bMat, dst, G, K, N, bOff, rowStride)
		return
	}
	if j0 >= N {
		return
	}
	for g := range G {
		MatmulQKAcc64F16(a[g*K:(g+1)*K], bMat, dst[g*N+j0:g*N+N], 1, K, N-j0, bOff+j0*rowStride, rowStride)
	}
}

// MatmulAVAcc64GroupF16 computes dst[G,hd] = scores[G,nKeys] · V_head[nKeys,hd] over a value cache of IEEE binary16 bits,
// f64-accumulated — G query heads sharing one KV head's V rows. Bit-identical to calling MatmulAVAcc64F16 once per head g.
//
// Output contract: overwrites dst; do not pre-zero. acc is scratch: its contents on entry are ignored (cleared per output row),
// and only a prefix is used.
func MatmulAVAcc64GroupF16(scores []float32, vals []uint16, dst []float32, acc []float64, G, nKeys, hd, headOff, rowStride int) {
	checkMatmulAVAcc64Group(len(scores), len(vals), len(dst), len(acc), G, nKeys, hd, headOff, rowStride)
	d0 := avAcc64GroupBlocksF16(scores, vals, dst, G, nKeys, hd, headOff, rowStride)
	if d0 >= hd {
		return
	}
	if d0 == 0 { // no kernel for this G: the G-row call, whose rows share their value loads where a kernel exists
		if G > 0 {
			MatmulAVAcc64F16(scores, vals, dst, acc[:hd], G, nKeys, hd, headOff, rowStride)
		}
		return
	}
	span := hd - d0
	for g := range G {
		MatmulAVAcc64F16(scores[g*nKeys:(g+1)*nKeys], vals, dst[g*hd+d0:g*hd+hd], acc[:span], 1, nKeys, span, headOff+d0, rowStride)
	}
}
