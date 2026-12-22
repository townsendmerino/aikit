//go:build !amd64

package attn

// qkAcc64Rows and avAcc64Rows take several query rows at once where a kernel exists (amd64). Here every row runs on its own.

func qkAcc64Rows[T kvElem](a []float32, bMat []T, dst []float32, M, K, N, bOff, rowStride int) (rows, keys int) {
	return 0, 0
}

func avAcc64Rows[T kvElem](scores []float32, vals []T, dst []float32, M, nKeys, hd, headOff, rowStride int) (rows, dims int) {
	return 0, 0
}
