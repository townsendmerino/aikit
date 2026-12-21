//go:build !amd64

package linalg

func kqTileRows(M, K int) int { return 0 }

func kqInterleave4(ws *Workspace, aq []int8, K, mt int) {}

func kqTiledSpan(kqKind uint8, aq []int8, aS []float32, sums []int32, asumf []float32, raw []byte, dst []float32, M, K, N, nG, mt, n0, n1 int) {
	panic("linalg: kqTiledSpan without the amd64 tile")
}

func matmulQ4KTiled(ws *Workspace, aq []int8, aS []float32, sums []int32, asumf []float32, raw []byte, dst []float32, M, K, N, nG, mt int) {
	panic("linalg: matmulQ4KTiled without the amd64 tile")
}

func matmulQ5KTiled(ws *Workspace, aq []int8, aS []float32, sums []int32, asumf []float32, raw []byte, dst []float32, M, K, N, nG, mt int) {
	panic("linalg: matmulQ5KTiled without the amd64 tile")
}

func matmulQ6KTiled(ws *Workspace, aq []int8, aS []float32, raw []byte, dst []float32, M, K, N, nG, mt int) {
	panic("linalg: matmulQ6KTiled without the amd64 tile")
}
