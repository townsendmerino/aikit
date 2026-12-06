//go:build amd64

package linalg

import (
	"math/rand/v2"
	"testing"
)

// BenchmarkKS18Probe (KS18 pricing, not for merge): the byte tile's kernel alone over a 128 KB activation panel,
// in the shipped loop order (every 4-row block for one column, then the next column: cb1) and blocked over cb
// columns (each 4-row block meets cb columns before the next block), and over one L1-resident 4-row block (l1).
func BenchmarkKS18Probe(b *testing.B) {
	r := rand.New(rand.NewPCG(1, 2))
	for _, K := range []int{1536, 8960} {
		nFull := K / 32
		mb := ((128 << 10) / K) &^ 3
		const ncol = 64
		act := make([]uint8, mb*K)
		for i := range act {
			act[i] = uint8(r.IntN(256))
		}
		w8 := make([]int8, ncol*K)
		for i := range w8 {
			w8[i] = int8(r.IntN(16) - 8)
		}
		corr := make([]int32, ncol*nFull*8)
		sc := make([]float32, ncol*nFull)
		for i := range sc {
			sc[i] = 0.01
		}
		var out [4]float32
		macs := float64(ncol) * float64(mb) * float64(K)
		for _, kern := range ks18Kernels {
			for _, cb := range []int{1, 0} {
				name := kern.name + "/" + map[int]string{0: "l1", 1: "cb1"}[cb]
				b.Run(map[int]string{1536: "K1536", 8960: "K8960"}[K]+"/"+name, func(b *testing.B) {
					for b.Loop() {
						if cb == 0 {
							for rep := 0; rep < mb/4; rep++ {
								for j := range ncol {
									kern.fn(&act[0], K, &w8[j*K], &corr[j*nFull*8], &sc[j*nFull], &out[0], nFull)
								}
							}
							continue
						}
						for j0 := 0; j0 < ncol; j0 += cb {
							for i := 0; i < mb; i += 4 {
								for j := j0; j < j0+cb; j++ {
									kern.fn(&act[i*K], K, &w8[j*K], &corr[j*nFull*8], &sc[j*nFull], &out[0], nFull)
								}
							}
						}
					}
					b.ReportMetric(macs/(float64(b.Elapsed().Nanoseconds())/float64(b.N)), "GMAC/s")
				})
			}
		}
	}
}
