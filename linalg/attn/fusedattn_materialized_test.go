package attn

import (
	"math"
	"math/rand/v2"
	"testing"
)

// mmF64 is a plain overwrite matmul: dst[M,N] = a[M,K] . b[N,K]^T.
func mmF64(a, b, dst []float32, M, K, N int) {
	for i := range M {
		for j := range N {
			var s float64
			for d := range K {
				s += float64(a[i*K+d]) * float64(b[j*K+d])
			}
			dst[i*N+j] = float32(s)
		}
	}
}

// TestAttendTileFused_matchesMaterializedF64 checks both fused entries against a float64 materialized QK -> masked softmax -> AV over
// key counts around the 512 block boundary, ragged per-row windows (empty, single key, starting or ending mid-block, out-of-range
// bounds clipped), dirty scratch and a dirty output.
func TestAttendTileFused_matchesMaterializedF64(t *testing.T) {
	r := rand.New(rand.NewPCG(31, 32))
	for _, nKeys := range []int{1, 2, 7, 511, 512, 513, 1023, 1024, 1025, 1600} {
		for _, kt := range []int{1, 2, 5} {
			for _, hd := range []int{1, 3, 8} {
				for trial := range 6 {
					qh := make([]float32, kt*hd)
					keys := make([]float32, nKeys*hd)
					vals := make([]float32, nKeys*hd)
					for i := range qh {
						qh[i] = float32(r.NormFloat64())
					}
					for i := range keys {
						keys[i] = float32(r.NormFloat64())
						vals[i] = float32(r.NormFloat64())
					}
					scale := 1 / math.Sqrt(float64(hd))
					if trial == 5 {
						scale = 40 // sharp rows: a later block's max dwarfs the earlier ones
					}
					lo := make([]int, kt)
					hi := make([]int, kt)
					for i := range kt {
						switch (trial + i) % 6 {
						case 0:
							lo[i], hi[i] = 0, nKeys-1
						case 1:
							lo[i] = r.IntN(nKeys)
							hi[i] = lo[i] // single key
						case 2:
							lo[i], hi[i] = 5, 4 // empty
						case 3:
							lo[i] = r.IntN(nKeys)
							hi[i] = lo[i] + r.IntN(nKeys-lo[i])
						case 4:
							lo[i], hi[i] = 0, r.IntN(nKeys)
						case 5:
							lo[i], hi[i] = max(0, nKeys-3), nKeys-1
						}
					}
					kh := make([]float32, nKeys*hd)
					vBlk := make([]float32, nKeys*hd)
					GatherVBlockMajor(kh, vBlk, keys, vals, 0, hd, hd, nKeys)

					want := make([]float64, kt*hd)
					for i := range kt {
						if lo[i] > hi[i] {
							continue
						}
						sc := make([]float64, nKeys)
						m := math.Inf(-1)
						for j := lo[i]; j <= hi[i]; j++ {
							var s float64
							for d := range hd {
								s += float64(qh[i*hd+d]) * float64(keys[j*hd+d])
							}
							sc[j] = s * scale
							m = math.Max(m, sc[j])
						}
						var sum float64
						for j := lo[i]; j <= hi[i]; j++ {
							sc[j] = math.Exp(sc[j] - m)
							sum += sc[j]
						}
						for j := lo[i]; j <= hi[i]; j++ {
							for d := range hd {
								want[i*hd+d] += sc[j] / sum * float64(vals[j*hd+d])
							}
						}
					}
					for _, contract := range []bool{false, true} {
						sc := NewFusedAttnScratch(kt, hd)
						for _, b := range [][]float32{sc.SBlk, sc.Tmp, sc.Acc, sc.MRun, sc.LRun} {
							for i := range b {
								b[i] = float32(math.NaN()) // "contents on entry are ignored"
							}
						}
						ch := make([]float32, kt*hd)
						for i := range ch {
							ch[i] = float32(math.NaN()) // "overwrites ch"
						}
						var ok bool
						if contract {
							ok = AttendTileFusedContractExp(mmF64, qh, kh, vBlk, ch, sc, kt, hd, nKeys, scale, lo, hi)
						} else {
							ok = AttendTileFused(mmF64, qh, kh, vBlk, ch, sc, kt, hd, nKeys, scale, lo, hi)
						}
						if !ok {
							t.Fatalf("declined with fitting scratch")
						}
						for i := range ch {
							if d := math.Abs(float64(ch[i]) - want[i]); !(d <= 2e-4*(1+math.Abs(want[i]))) {
								t.Errorf("contract=%v nKeys=%d kt=%d hd=%d trial=%d row %d (lo=%d hi=%d): ch[%d] = %v, materialized %v", contract, nKeys, kt, hd, trial, i/hd, lo[i/hd], hi[i/hd], i, ch[i], want[i])
								break
							}
						}
					}
				}
			}
		}
	}
}
