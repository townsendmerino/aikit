//go:build !amd64

package linalg

// dotQ4K is the per-row Q4_K dot every Q4_K matmul calls (q4k.go). Portable Go until an arch kernel
// replaces it on this architecture.
func dotQ4K(row []byte, aq []int8, aS []float32, sums []int32, asumf []float32, K int) float32 {
	return dotQ4KGo(row, aq, aS, sums, K)
}

// q4kTileRows takes no rows here: the Q4_K tile is amd64's, and every row runs dotQ4K.
func q4kTileRows(row []byte, aq []int8, aS, asumf, dst []float32, M, N, K, nG, n int) int { return 0 }
