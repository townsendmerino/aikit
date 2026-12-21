package linalg

import (
	"fmt"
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
		raw5 := q5kTestRows(r, sh.N, K, false)
		b.Run("q5k/"+sh.name, func(b *testing.B) {
			ws := serialWS()
			b.SetBytes(int64(len(raw5)))
			for b.Loop() {
				matmulQ5K(ws, a, raw5, dst, 1, K, sh.N)
			}
		})
		raw6 := q6kTestRows(r, sh.N, K, 0)
		b.Run("q6k/"+sh.name, func(b *testing.B) {
			ws := serialWS()
			b.SetBytes(int64(len(raw6)))
			for b.Loop() {
				matmulQ6K(ws, a, raw6, dst, 1, K, sh.N)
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

// BenchmarkKQuantPrefill is the Q4_K, Q5_K, Q6_K and per-32 W8A8 matmuls at M > 1 on one core, as a batched prompt runs them: the
// batched tiles on arm64 (Q4_K, W8A8) and amd64 (Q4_K, Q5_K, Q6_K).
func BenchmarkKQuantPrefill(b *testing.B) {
	r := rand.New(rand.NewPCG(103, 104))
	const K, N = 3072, 2048
	raw := q4kTestRows(r, N, K, false)
	raw5 := q5kTestRows(r, N, K, false)
	raw6 := q6kTestRows(r, N, K, 0)
	bQ, bS := make([]int8, N*K), make([]float32, N)
	for i := range bQ {
		bQ[i] = int8(r.IntN(255) - 127)
	}
	for i := range bS {
		bS[i] = 0.01
	}
	for _, M := range []int{32, 128} {
		a, dst := make([]float32, M*K), make([]float32, M*N)
		for i := range a {
			a[i] = float32(r.NormFloat64())
		}
		ws := serialWS()
		run := func(name string, f func()) {
			b.Run(fmt.Sprintf("%s/M%d", name, M), func(b *testing.B) {
				for b.Loop() {
					f()
				}
				b.ReportMetric(float64(M*K*N)*float64(b.N)/float64(b.Elapsed().Nanoseconds()), "GMAC/s")
			})
		}
		run("q4k", func() { matmulQ4K(ws, a, raw, dst, M, K, N) })
		run("q5k", func() { matmulQ5K(ws, a, raw5, dst, M, K, N) })
		run("q6k", func() { matmulQ6K(ws, a, raw6, dst, M, K, N) })
		run("w8a8g32", func() { matmulW8A8Grouped(ws, 32, a, bQ, bS, dst, M, K, N) })
	}
}
