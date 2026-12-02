package linalg

import (
	"math/rand/v2"
	"testing"
)

// BenchmarkKQuantDecodeDots is the decode (M = 1) matmul of a q4k load's two main kinds on one core: the Q4_K kind, and the
// W8A8 kind under per-32 activation scales (which a q4k load's widened Q5_K and Q6_K tensors and an int8int8 load run), at a
// cache-resident and a streamed shape. It runs on every architecture, so perfgate compares these kinds on arm64 too.
func BenchmarkKQuantDecodeDots(b *testing.B) {
	r := rand.New(rand.NewPCG(101, 102))
	const K = 3072
	a := make([]float32, K)
	for i := range a {
		a[i] = float32(r.NormFloat64())
	}
	for _, sh := range []struct {
		name string
		N    int
	}{{"resident", 32}, {"streamed", 32768}} {
		dst := make([]float32, sh.N)
		raw := q4kTestRows(r, sh.N, K, false)
		b.Run("q4k/"+sh.name, func(b *testing.B) {
			ws := serialWS()
			b.SetBytes(int64(len(raw)))
			for b.Loop() {
				matmulQ4K(ws, a, raw, dst, 1, K, sh.N)
			}
		})
		bQ, bS := make([]int8, sh.N*K), make([]float32, sh.N)
		for i := range bQ {
			bQ[i] = int8(r.IntN(255) - 127)
		}
		for i := range bS {
			bS[i] = 0.01
		}
		b.Run("w8a8g32/"+sh.name, func(b *testing.B) {
			ws := serialWS()
			b.SetBytes(int64(len(bQ)))
			for b.Loop() {
				matmulW8A8Grouped(ws, 32, a, bQ, bS, dst, 1, K, sh.N)
			}
		})
	}
}
