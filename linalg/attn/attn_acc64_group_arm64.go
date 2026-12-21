//go:build arm64

package attn

//go:noescape
func avAcc64NEON8G6(scores *float32, scoresRowStrideBytes int, vals *float32, nKeys int, rowStrideBytes int, dst *float32, dstRowStrideBytes int)

//go:noescape
func avAcc64NEON8G6F16(scores *float32, scoresRowStrideBytes int, vals *uint16, nKeys int, rowStrideBytes int, dst *float32, dstRowStrideBytes int)

//go:noescape
func avAcc64NEON8G7(scores *float32, scoresRowStrideBytes int, vals *float32, nKeys int, rowStrideBytes int, dst *float32, dstRowStrideBytes int)

//go:noescape
func avAcc64NEON8G7F16(scores *float32, scoresRowStrideBytes int, vals *uint16, nKeys int, rowStrideBytes int, dst *float32, dstRowStrideBytes int)

//go:noescape
func qkAcc64NEON8G6(q *float32, qStrideBytes int, rows *float32, rowStrideBytes int, k4 int, nBlocks int, dst *float32, dstRowStrideBytes int)

//go:noescape
func qkAcc64NEON8G6F16(q *float32, qStrideBytes int, rows *uint16, rowStrideBytes int, k4 int, nBlocks int, dst *float32, dstRowStrideBytes int)

//go:noescape
func qkAcc64NEON4G7(q *float32, qStrideBytes int, rows *float32, rowStrideBytes int, k4 int, nBlocks int, dst *float32, dstRowStrideBytes int)

//go:noescape
func qkAcc64NEON4G7F16(q *float32, qStrideBytes int, rows *uint16, rowStrideBytes int, k4 int, nBlocks int, dst *float32, dstRowStrideBytes int)

// avAcc64GroupBlocks runs G=6 or G=7 queries' scores·V through the NEON 8-dim
// block kernel for as many whole 8-dim blocks as hd holds and returns the first
// dim it did not compute; the caller finishes any tail with the Go per-key loop
// in the same key-ascending order.
func avAcc64GroupBlocks(scores, vals, dst []float32, G, nKeys, hd, headOff, rowStride int) int {
	if nKeys == 0 || hd < 8 {
		return 0
	}
	switch G {
	case 6:
		d0 := 0
		for ; d0+8 <= hd; d0 += 8 {
			avAcc64NEON8G6(&scores[0], nKeys*4, &vals[headOff+d0], nKeys, rowStride*4, &dst[d0], hd*4)
		}
		return d0
	case 7:
		d0 := 0
		for ; d0+8 <= hd; d0 += 8 {
			avAcc64NEON8G7(&scores[0], nKeys*4, &vals[headOff+d0], nKeys, rowStride*4, &dst[d0], hd*4)
		}
		return d0
	default:
		return 0
	}
}

// qkAcc64GroupKeys runs G=6 (8-key blocks) or G=7 (4-key blocks) queries' q·Kᵀ
// through the NEON grouped kernel and returns the number of keys written; the
// caller finishes any tail keys with the Go per-head chain.
func qkAcc64GroupKeys(a, bMat, dst []float32, G, K, N, bOff, rowStride int) int {
	if K == 0 || K%4 != 0 {
		return 0
	}
	switch G {
	case 6:
		nBlocks := N / 8
		if nBlocks == 0 {
			return 0
		}
		qkAcc64NEON8G6(&a[0], K*4, &bMat[bOff], rowStride*4, K/4, nBlocks, &dst[0], N*4)
		return nBlocks * 8
	case 7:
		nBlocks := N / 4
		if nBlocks == 0 {
			return 0
		}
		qkAcc64NEON4G7(&a[0], K*4, &bMat[bOff], rowStride*4, K/4, nBlocks, &dst[0], N*4)
		return nBlocks * 4
	default:
		return 0
	}
}

// avAcc64GroupBlocksF16 runs G=6 or G=7 queries' scores·V over an IEEE binary16
// value cache through the NEON 8-dim block kernel and returns the first dim it
// did not compute.
func avAcc64GroupBlocksF16(scores []float32, vals []uint16, dst []float32, G, nKeys, hd, headOff, rowStride int) int {
	if nKeys == 0 || hd < 8 {
		return 0
	}
	switch G {
	case 6:
		d0 := 0
		for ; d0+8 <= hd; d0 += 8 {
			avAcc64NEON8G6F16(&scores[0], nKeys*4, &vals[headOff+d0], nKeys, rowStride*2, &dst[d0], hd*4)
		}
		return d0
	case 7:
		d0 := 0
		for ; d0+8 <= hd; d0 += 8 {
			avAcc64NEON8G7F16(&scores[0], nKeys*4, &vals[headOff+d0], nKeys, rowStride*2, &dst[d0], hd*4)
		}
		return d0
	default:
		return 0
	}
}

// qkAcc64GroupKeysF16 runs G=6 (8-key blocks) or G=7 (4-key blocks) queries'
// q·Kᵀ over an IEEE binary16 key cache through the NEON grouped kernel and
// returns the number of keys written.
func qkAcc64GroupKeysF16(a []float32, bMat []uint16, dst []float32, G, K, N, bOff, rowStride int) int {
	if K == 0 || K%4 != 0 {
		return 0
	}
	switch G {
	case 6:
		nBlocks := N / 8
		if nBlocks == 0 {
			return 0
		}
		qkAcc64NEON8G6F16(&a[0], K*4, &bMat[bOff], rowStride*2, K/4, nBlocks, &dst[0], N*4)
		return nBlocks * 8
	case 7:
		nBlocks := N / 4
		if nBlocks == 0 {
			return 0
		}
		qkAcc64NEON4G7F16(&a[0], K*4, &bMat[bOff], rowStride*2, K/4, nBlocks, &dst[0], N*4)
		return nBlocks * 4
	default:
		return 0
	}
}
