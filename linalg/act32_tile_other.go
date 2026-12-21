//go:build !arm64

package linalg

// act32TileRows is zero off arm64: no activation row is interleaved, and every row runs the one-row dots.
func act32TileRows(M, K int) int { return 0 }

func act32Interleave(ws *Workspace, aq []int8, aS []float32, M, K, nG int) {}

func q4kTileSums(sums []int32, sumf []float32, M, K, nG int) {}

func q4kTileSpan(raw []byte, aq []int8, aS, sumf, dst []float32, M, K, N, nG, n0, n1 int) {}

func q5kTileSpan(raw []byte, aq []int8, aS, sumf, dst []float32, M, K, N, nG, n0, n1 int) {}

func q6kTileSpan(raw []byte, aq []int8, aS, dst []float32, M, K, N, nG, n0, n1 int) {}
