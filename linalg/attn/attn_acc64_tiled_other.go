//go:build !amd64

package attn

// qkAcc64TiledKeys has no vector port off amd64: MatmulQKAcc64Tiled's Go loop computes every key.
func qkAcc64TiledKeys(qw []float64, tiles, dst []float32, K, N, tileStride int) int { return 0 }
