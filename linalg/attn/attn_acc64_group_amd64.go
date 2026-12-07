//go:build amd64

package attn

import "github.com/townsendmerino/aikit/v2/internal/cpufeat"

//go:noescape
func qkAcc64Group6AVX4(q *float32, qStrideBytes int, rows *float32, rowStrideBytes int, k4 int, nBlocks int, dst *float32, dstStrideBytes int)

//go:noescape
func qkAcc64Group7AVX4(q *float32, qStrideBytes int, rows *float32, rowStrideBytes int, k4 int, nBlocks int, dst *float32, dstStrideBytes int)

//go:noescape
func avAcc64Group6AVX8(scores *float32, scoreStrideBytes int, vals *float32, nKeys int, rowStrideBytes int, dst *float32, dstStrideBytes int)

//go:noescape
func avAcc64Group7AVX8(scores *float32, scoreStrideBytes int, vals *float32, nKeys int, rowStrideBytes int, dst *float32, dstStrideBytes int)

//go:noescape
func qkAcc64Group6AVX4F16(q *float32, qStrideBytes int, rows *uint16, rowStrideBytes int, k4 int, nBlocks int, dst *float32, dstStrideBytes int)

//go:noescape
func qkAcc64Group7AVX4F16(q *float32, qStrideBytes int, rows *uint16, rowStrideBytes int, k4 int, nBlocks int, dst *float32, dstStrideBytes int)

//go:noescape
func avAcc64Group6AVX8F16(scores *float32, scoreStrideBytes int, vals *uint16, nKeys int, rowStrideBytes int, dst *float32, dstStrideBytes int)

//go:noescape
func avAcc64Group7AVX8F16(scores *float32, scoreStrideBytes int, vals *uint16, nKeys int, rowStrideBytes int, dst *float32, dstStrideBytes int)

func qkAcc64GroupKeys(a, bMat, dst []float32, G, K, N, bOff, rowStride int) int {
	if !cpufeat.HasAVX2 || K == 0 || K%4 != 0 || N < 4 {
		return 0
	}
	nBlocks := N / 4
	switch G {
	case 6:
		qkAcc64Group6AVX4(&a[0], K*4, &bMat[bOff], rowStride*4, K/4, nBlocks, &dst[0], N*4)
		return nBlocks * 4
	case 7:
		qkAcc64Group7AVX4(&a[0], K*4, &bMat[bOff], rowStride*4, K/4, nBlocks, &dst[0], N*4)
		return nBlocks * 4
	default:
		return 0
	}
}

func avAcc64GroupBlocks(scores, vals, dst []float32, G, nKeys, hd, headOff, rowStride int) int {
	if !cpufeat.HasAVX2 || nKeys == 0 || hd < 8 {
		return 0
	}
	switch G {
	case 6:
		d0 := 0
		for ; d0+8 <= hd; d0 += 8 {
			avAcc64Group6AVX8(&scores[0], nKeys*4, &vals[headOff+d0], nKeys, rowStride*4, &dst[d0], hd*4)
		}
		return d0
	case 7:
		d0 := 0
		for ; d0+8 <= hd; d0 += 8 {
			avAcc64Group7AVX8(&scores[0], nKeys*4, &vals[headOff+d0], nKeys, rowStride*4, &dst[d0], hd*4)
		}
		return d0
	default:
		return 0
	}
}

func qkAcc64GroupKeysF16(a []float32, bMat []uint16, dst []float32, G, K, N, bOff, rowStride int) int {
	if !cpufeat.HasAVX2 || !cpufeat.HasF16C || K == 0 || K%4 != 0 || N < 4 {
		return 0
	}
	nBlocks := N / 4
	switch G {
	case 6:
		qkAcc64Group6AVX4F16(&a[0], K*4, &bMat[bOff], rowStride*2, K/4, nBlocks, &dst[0], N*4)
		return nBlocks * 4
	case 7:
		qkAcc64Group7AVX4F16(&a[0], K*4, &bMat[bOff], rowStride*2, K/4, nBlocks, &dst[0], N*4)
		return nBlocks * 4
	default:
		return 0
	}
}

func avAcc64GroupBlocksF16(scores []float32, vals []uint16, dst []float32, G, nKeys, hd, headOff, rowStride int) int {
	if !cpufeat.HasAVX2 || !cpufeat.HasF16C || nKeys == 0 || hd < 8 {
		return 0
	}
	switch G {
	case 6:
		d0 := 0
		for ; d0+8 <= hd; d0 += 8 {
			avAcc64Group6AVX8F16(&scores[0], nKeys*4, &vals[headOff+d0], nKeys, rowStride*2, &dst[d0], hd*4)
		}
		return d0
	case 7:
		d0 := 0
		for ; d0+8 <= hd; d0 += 8 {
			avAcc64Group7AVX8F16(&scores[0], nKeys*4, &vals[headOff+d0], nKeys, rowStride*2, &dst[d0], hd*4)
		}
		return d0
	default:
		return 0
	}
}
