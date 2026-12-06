//go:build !amd64 && !arm64

package linalg

// dotQ4K is the per-row Q4_K dot every Q4_K matmul calls (q4k.go). Portable Go until an arch kernel
// replaces it on this architecture.
func dotQ4K(row []byte, aq []int8, aS []float32, sums []int32, asumf []float32, K int) float32 {
	return dotQ4KGo(row, aq, aS, sums, K)
}

// q4kDot4Cols has no kernel here: it takes no columns, and every one runs dotQ4K.
func q4kDot4Cols(raw []byte, aq []int8, aS []float32, sums []int32, dst []float32, m0, M, K, N, nG, n, n1 int) int {
	return 0
}
