package attn

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
)

func TestMatmulQKAcc64GroupF16_matchesUngrouped(t *testing.T) {
	rng := rand.New(rand.NewPCG(42, 7))
	for _, G := range []int{1, 4, 6, 7, 8} {
		for _, K := range []int{4, 12, 64, 128} {
			for _, N := range []int{1, 3, 4, 7, 16, 65, 130} {
				rowStride := 2*K + 3
				bOff := K
				q := randVec(rng, G*K)
				bF32 := randVec(rng, N*rowStride)
				bH := make([]uint16, len(bF32))
				linalg.F32ToF16Slice(bH, bF32)

				want := make([]float32, G*N)
				for g := range G {
					MatmulQKAcc64F16(q[g*K:(g+1)*K], bH, want[g*N:(g+1)*N], 1, K, N, bOff, rowStride)
				}
				got := make([]float32, G*N)
				MatmulQKAcc64GroupF16(q, bH, got, G, K, N, bOff, rowStride)
				for i := range want {
					if math.Float32bits(want[i]) != math.Float32bits(got[i]) {
						t.Fatalf("QK F16 G=%d K=%d N=%d i=%d: want %x (%v) got %x (%v)",
							G, K, N, i, math.Float32bits(want[i]), want[i], math.Float32bits(got[i]), got[i])
					}
				}
			}
		}
	}
}

func TestMatmulAVAcc64GroupF16_matchesUngrouped(t *testing.T) {
	rng := rand.New(rand.NewPCG(99, 11))
	for _, G := range []int{1, 4, 6, 7, 8} {
		for _, hd := range []int{4, 8, 12, 64, 128} {
			for _, nKeys := range []int{0, 1, 3, 8, 33, 130} {
				rowStride := 2*hd + 5
				headOff := hd
				scores := randVec(rng, G*nKeys)
				vF32 := randVec(rng, max(1, nKeys)*rowStride)
				vH := make([]uint16, len(vF32))
				linalg.F32ToF16Slice(vH, vF32)

				want := make([]float32, G*hd)
				acc1 := make([]float64, hd)
				for g := range G {
					MatmulAVAcc64F16(scores[g*nKeys:(g+1)*nKeys], vH, want[g*hd:(g+1)*hd], acc1, 1, nKeys, hd, headOff, rowStride)
				}
				got := make([]float32, G*hd)
				accG := make([]float64, G*hd)
				MatmulAVAcc64GroupF16(scores, vH, got, accG, G, nKeys, hd, headOff, rowStride)
				for i := range want {
					if math.Float32bits(want[i]) != math.Float32bits(got[i]) {
						t.Fatalf("AV F16 G=%d hd=%d nKeys=%d i=%d: want %x (%v) got %x (%v)",
							G, hd, nKeys, i, math.Float32bits(want[i]), want[i], math.Float32bits(got[i]), got[i])
					}
				}
			}
		}
	}
}

func TestMatmulQKAcc64GroupAVX_matchesUngrouped(t *testing.T) {
	rng := rand.New(rand.NewPCG(123, 456))
	for _, G := range []int{6, 7} {
		for _, K := range []int{4, 64, 128} {
			for _, N := range []int{1, 4, 7, 17, 130} {
				rowStride := 2*K + 3
				bOff := K
				q := randVec(rng, G*K)
				bMat := randVec(rng, N*rowStride)
				want := make([]float32, G*N)
				for g := range G {
					MatmulQKAcc64(q[g*K:(g+1)*K], bMat, want[g*N:(g+1)*N], 1, K, N, bOff, rowStride)
				}
				got := make([]float32, G*N)
				MatmulQKAcc64Group(q, bMat, got, G, K, N, bOff, rowStride)
				for i := range want {
					if math.Float32bits(want[i]) != math.Float32bits(got[i]) {
						t.Fatalf("QK F32 G=%d K=%d N=%d i=%d: want %x (%v) got %x (%v)",
							G, K, N, i, math.Float32bits(want[i]), want[i], math.Float32bits(got[i]), got[i])
					}
				}
			}
		}
	}
}

func TestMatmulAVAcc64GroupAVX_matchesUngrouped(t *testing.T) {
	rng := rand.New(rand.NewPCG(789, 101))
	for _, G := range []int{6, 7} {
		for _, hd := range []int{8, 12, 64, 128} {
			for _, nKeys := range []int{0, 1, 5, 33, 130} {
				rowStride := 2*hd + 5
				headOff := hd
				scores := randVec(rng, G*nKeys)
				vals := randVec(rng, max(1, nKeys)*rowStride)
				want := make([]float32, G*hd)
				acc1 := make([]float64, hd)
				for g := range G {
					MatmulAVAcc64(scores[g*nKeys:(g+1)*nKeys], vals, want[g*hd:(g+1)*hd], acc1, 1, nKeys, hd, headOff, rowStride)
				}
				got := make([]float32, G*hd)
				accG := make([]float64, G*hd)
				MatmulAVAcc64Group(scores, vals, got, accG, G, nKeys, hd, headOff, rowStride)
				for i := range want {
					if math.Float32bits(want[i]) != math.Float32bits(got[i]) {
						t.Fatalf("AV F32 G=%d hd=%d nKeys=%d i=%d: want %x (%v) got %x (%v)",
							G, hd, nKeys, i, math.Float32bits(want[i]), want[i], math.Float32bits(got[i]), got[i])
					}
				}
			}
		}
	}
}
