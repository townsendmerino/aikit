//go:build amd64

package attn

// SKETCH (KS2 mechanisms B and C, branch ks-attn-qktranspose; not wired into any dispatch).

// qkAcc64AVX16T is qkAcc64AVX16 with each row read four dims at a time and transposed in registers; qw is q widened to f64.
//
//go:noescape
func qkAcc64AVX16T(qw *float64, rows *float32, rowStrideBytes int, k4 int, n16 int, dst *float32)

// qkAcc64AVX16TP is qkAcc64AVX16T with one software prefetch per row per cache line; K must be a multiple of 16 (k16 = K/16).
//
//go:noescape
func qkAcc64AVX16TP(qw *float64, rows *float32, rowStrideBytes int, k16 int, n16 int, dst *float32)

// qkAcc64AVX32Tiled is the key-tiled layout's QK (mechanism D): n32 groups of two 16-key tiles, each tile [k][16] f32.
//
//go:noescape
func qkAcc64AVX32Tiled(qw *float64, tiles *float32, k int, n32 int, dst *float32)

// qktTile copies n keys (n a multiple of 16) of rows, K wide and stride apart, into the tiled layout.
func qktTile(rows []float32, K, stride, n int) []float32 {
	t := make([]float32, n*K)
	for j := range n {
		tile, lane := j/16, j%16
		for d := range K {
			t[tile*16*K+d*16+lane] = rows[j*stride+d]
		}
	}
	return t
}
