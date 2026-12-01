//go:build amd64

package attn

import "github.com/townsendmerino/aikit/internal/cpufeat"

// qkAcc64AVX32Tiled computes n32 groups of two key tiles (32 keys) against qw (K dims, ascending d), one key per f64 lane, eight
// accumulators, and stores the 32 dots narrowed to f32 at dst. tiles points at the first tile; tiles are tileStrideBytes apart.
// Only safe when cpufeat.HasAVX2.
//
//go:noescape
func qkAcc64AVX32Tiled(qw *float64, tiles *float32, k int, n32 int, tileStrideBytes int, dst *float32)

// qkAcc64TiledKeys runs whole 32-key groups of full tiles through qkAcc64AVX32Tiled and returns the keys it wrote; the caller's Go
// loop finishes the rest, the same arithmetic in the same order.
func qkAcc64TiledKeys(qw []float64, tiles, dst []float32, K, N, tileStride int) int {
	if !cpufeat.HasAVX2 || K == 0 {
		return 0
	}
	n32 := N / (2 * KeyTileWidth)
	if n32 == 0 {
		return 0
	}
	qkAcc64AVX32Tiled(&qw[0], &tiles[0], K, n32, tileStride*4, &dst[0])
	return n32 * 2 * KeyTileWidth
}
