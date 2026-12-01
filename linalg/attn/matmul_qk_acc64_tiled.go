package attn

// KeyTileWidth is the number of keys a key tile holds (MatmulQKAcc64Tiled).
const KeyTileWidth = 16

// MatmulQKAcc64Tiled computes dst[j] = q · key j for j < N, f64-accumulated, where the keys are stored in key tiles: key j lives in
// tile j/KeyTileWidth, which starts at element (j/KeyTileWidth)·tileStride of tiles and holds K rows of KeyTileWidth floats, dim d
// of key j at d·KeyTileWidth + j%KeyTileWidth. Reading a tile front to back walks the keys' dims in ascending order with sixteen
// keys side by side, which is what lets the vector kernels load sixteen keys' d-th elements as one line instead of gathering them.
//
// Each key's dot is the same sequential f64 fold over ascending d as MatmulQKAcc64's, so the scores are bit-identical to it on the
// same keys (TestMatmulQKAcc64Tiled_matchesRowLayout). qw is caller scratch of at least K float64 (q widened once per call).
//
// Output contract: overwrites dst[:N]; do not pre-zero. Lanes of a partial last tile past N are not read into any output.
func MatmulQKAcc64Tiled(q, tiles, dst []float32, qw []float64, K, N, tileStride int) {
	checkMatmulQKAcc64Tiled(len(q), len(tiles), len(dst), len(qw), K, N, tileStride)
	if N == 0 {
		return
	}
	for d := range K {
		qw[d] = float64(q[d])
	}
	j := qkAcc64TiledKeys(qw, tiles, dst, K, N, tileStride)
	for ; j < N; j++ {
		base := (j/KeyTileWidth)*tileStride + j%KeyTileWidth
		var s float64
		for d := range K {
			s += qw[d] * float64(tiles[base+d*KeyTileWidth])
		}
		dst[j] = float32(s)
	}
}

func checkMatmulQKAcc64Tiled(qLen, tilesLen, dstLen, qwLen, K, N, tileStride int) {
	if K < 0 || N < 0 || tileStride < K*KeyTileWidth {
		panic("linalg: MatmulQKAcc64Tiled invalid shape")
	}
	if qLen < K || qwLen < K || dstLen < N {
		panic("linalg: MatmulQKAcc64Tiled q, qw or dst too short")
	}
	if N > 0 {
		last := (N - 1) / KeyTileWidth
		if tilesLen < last*tileStride+K*KeyTileWidth {
			panic("linalg: MatmulQKAcc64Tiled tiles too short for the given shape")
		}
	}
}
