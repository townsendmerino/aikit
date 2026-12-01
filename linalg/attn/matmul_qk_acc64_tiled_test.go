package attn

import (
	"math"
	"math/rand/v2"
	"testing"
)

// tileKeysForTest lays n keys of rows (K wide, rowStride apart, starting at off) out as key tiles tileStride apart.
func tileKeysForTest(rows []float32, K, n, off, rowStride, tileStride int) []float32 {
	t := make([]float32, max(1, (n+KeyTileWidth-1)/KeyTileWidth)*tileStride)
	for j := range n {
		base := (j/KeyTileWidth)*tileStride + j%KeyTileWidth
		for d := range K {
			t[base+d*KeyTileWidth] = rows[off+j*rowStride+d]
		}
	}
	return t
}

// TestMatmulQKAcc64Tiled_matchesRowLayout pins MatmulQKAcc64Tiled bit for bit against MatmulQKAcc64 on the same keys in row layout,
// across head dims, key counts on and off the 16- and 32-key boundaries, and tile strides with room between tiles (interleaved KV
// heads). "cancel" data (q all ones; elements of ±2^30 or small) makes an order change visible after the f32 narrowing, which
// normal-random data alone does not.
func TestMatmulQKAcc64Tiled_matchesRowLayout(t *testing.T) {
	rng := rand.New(rand.NewPCG(29, 31))
	for _, cancel := range []bool{false, true} {
		for _, K := range []int{1, 3, 4, 16, 64, 96, 128} {
			for _, N := range []int{0, 1, 15, 16, 17, 31, 32, 33, 64, 100, 129} {
				for _, extraTile := range []int{0, 16, 3 * 16 * K} {
					tileStride := K*KeyTileWidth + extraTile
					rowStride := K + 7
					rows := make([]float32, max(1, N)*rowStride)
					for i := range rows {
						rows[i] = float32(rng.NormFloat64() * math.Exp2(float64(rng.IntN(40)-20)))
						if cancel {
							switch rng.IntN(3) {
							case 0:
								rows[i] = 1 << 30
							case 1:
								rows[i] = -(1 << 30)
							default:
								rows[i] = float32(rng.Float64())
							}
						}
					}
					q := make([]float32, K)
					for i := range q {
						q[i] = float32(rng.NormFloat64())
						if cancel {
							q[i] = 1
						}
					}
					want := make([]float32, N)
					if N > 0 && K > 0 {
						MatmulQKAcc64(q, rows, want, 1, K, N, 0, rowStride)
					}
					tiles := tileKeysForTest(rows, K, N, 0, rowStride, tileStride)
					got := make([]float32, N)
					for i := range got {
						got[i] = float32(math.NaN())
					}
					MatmulQKAcc64Tiled(q, tiles, got, make([]float64, K), K, N, tileStride)
					for j := range N {
						if math.Float32bits(got[j]) != math.Float32bits(want[j]) {
							t.Fatalf("cancel=%v K=%d N=%d tileStride=%d key %d: tiled %x, row layout %x", cancel, K, N, tileStride, j,
								math.Float32bits(got[j]), math.Float32bits(want[j]))
						}
					}
				}
			}
		}
	}
}
