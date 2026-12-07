//go:build !arm64 && !amd64

package attn

func avAcc64GroupBlocks(scores, vals, dst []float32, G, nKeys, hd, headOff, rowStride int) int {
	return 0
}

func qkAcc64GroupKeys(a, bMat, dst []float32, G, K, N, bOff, rowStride int) int {
	return 0
}

func avAcc64GroupBlocksF16(scores []float32, vals []uint16, dst []float32, G, nKeys, hd, headOff, rowStride int) int {
	return 0
}

func qkAcc64GroupKeysF16(a []float32, bMat []uint16, dst []float32, G, K, N, bOff, rowStride int) int {
	return 0
}
