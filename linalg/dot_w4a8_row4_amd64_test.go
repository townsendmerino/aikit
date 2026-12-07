//go:build amd64

package linalg

import (
	"fmt"
	"math"
	"math/rand/v2"
	"runtime"
	"sync"
	"testing"

	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
)

func repackCanonToRow4ForTest(canon []byte, N, K int) []byte {
	bpr := K / 2
	nGroups := K / 32
	out := make([]byte, N*bpr)
	for q := 0; q < N/4; q++ {
		base := q * 4 * bpr
		for g := 0; g < nGroups; g++ {
			gb := g * 16
			obase := base + g*64
			for r := 0; r < 4; r++ {
				src := canon[base+r*bpr+gb : base+r*bpr+gb+16]
				dst := out[obase+r*16 : obase+r*16+16]
				// Canonical: byte j has even=w[2j] in lo, odd=w[2j+1] in hi.
				// Split-half: byte i has w[i] in lo, w[i+16] in hi.
				var w [32]byte
				for j := 0; j < 16; j++ {
					w[2*j] = src[j] & 0x0F
					w[2*j+1] = src[j] >> 4
				}
				for i := 0; i < 16; i++ {
					dst[i] = w[i] | (w[i+16] << 4)
				}
			}
		}
	}
	return out
}

func repackScalesF32ToRow4ForTest(scales []float32, N, nGroups int) []float32 {
	out := make([]float32, N*nGroups)
	for q := 0; q < N/4; q++ {
		base := q * 4 * nGroups
		for g := 0; g < nGroups; g++ {
			for r := 0; r < 4; r++ {
				out[base+4*g+r] = scales[base+r*nGroups+g]
			}
		}
	}
	return out
}

func repackScalesF16ToRow4ForTest(scales []uint16, N, nGroups int) []uint16 {
	out := make([]uint16, N*nGroups)
	for q := 0; q < N/4; q++ {
		base := q * 4 * nGroups
		for g := 0; g < nGroups; g++ {
			for r := 0; r < 4; r++ {
				out[base+4*g+r] = scales[base+r*nGroups+g]
			}
		}
	}
	return out
}

func TestDotW4A8Row4FoldAVX2_bitIdenticalToCanonical(t *testing.T) {
	if !cpufeat.HasAVX2 {
		t.Skip("no AVX2")
	}
	rng := rand.New(rand.NewPCG(42, 99))
	for _, K := range []int{32, 64, 128, 256, 896, 1536, 4864} {
		nGroups := K / 32
		bpr := K / 2
		const N = 8
		act := make([]int8, K)
		for i := range act {
			act[i] = int8(rng.IntN(255) - 127)
		}
		canon := make([]byte, N*bpr)
		for i := range canon {
			canon[i] = byte(rng.Uint32())
		}
		scalesF16 := make([]uint16, N*nGroups)
		scalesF32 := make([]float32, N*nGroups)
		for i := range scalesF16 {
			v := float32(rng.Float64()*2-1) * 0.1
			scalesF16[i] = F32ToF16(v)
			scalesF32[i] = F16ToF32(scalesF16[i])
		}
		row4 := repackCanonToRow4ForTest(canon, N, K)
		s4F32 := repackScalesF32ToRow4ForTest(scalesF32, N, nGroups)
		s4F16 := repackScalesF16ToRow4ForTest(scalesF16, N, nGroups)

		for q := 0; q < N/4; q++ {
			var gotF32, gotF16 [4]float32
			dotW4A8Row4FoldAVX2(&act[0], &row4[q*4*bpr], &s4F32[q*4*nGroups], &gotF32[0], nGroups)
			if cpufeat.HasF16C {
				dotW4A8Row4FoldF16AVX2(&act[0], &row4[q*4*bpr], &s4F16[q*4*nGroups], &gotF16[0], nGroups)
			}
			for r := 0; r < 4; r++ {
				row := q*4 + r
				want := dotW4A8FoldAVX2(&act[0], &canon[row*bpr], &scalesF32[row*nGroups], nGroups)
				if math.Float32bits(gotF32[r]) != math.Float32bits(want) {
					t.Fatalf("K=%d row=%d f32: got=%v (%08x) want=%v (%08x)", K, row, gotF32[r], math.Float32bits(gotF32[r]), want, math.Float32bits(want))
				}
				if cpufeat.HasF16C && math.Float32bits(gotF16[r]) != math.Float32bits(want) {
					t.Fatalf("K=%d row=%d f16: got=%v (%08x) want=%v (%08x)", K, row, gotF16[r], math.Float32bits(gotF16[r]), want, math.Float32bits(want))
				}
			}
		}
	}
}

func BenchmarkDotW4A8Row4VsCanonical(b *testing.B) {
	if !cpufeat.HasAVX2 || !cpufeat.HasF16C {
		b.Skip("requires AVX2 + F16C")
	}
	shapes := []struct {
		name string
		K, N int
	}{
		{"0.5B_gate_K896_N4864", 896, 4864},
		{"1.5B_gate_K1536_N8960", 1536, 8960},
		{"1.5B_down_K8960_N1536", 8960, 1536},
		{"1.5B_lmhead_K1536_N151936", 1536, 151936},
	}
	rng := rand.New(rand.NewPCG(7, 13))
	for _, sh := range shapes {
		K, N := sh.K, sh.N
		nGroups := K / 32
		bpr := K / 2
		act := make([]int8, K)
		for i := range act {
			act[i] = int8(rng.IntN(255) - 127)
		}
		canon := make([]byte, N*bpr)
		for i := range canon {
			canon[i] = byte(rng.Uint32())
		}
		s16 := make([]uint16, N*nGroups)
		for i := range s16 {
			s16[i] = F32ToF16(float32(rng.Float64()*2-1) * 0.1)
		}
		row4 := repackCanonToRow4ForTest(canon, N, K)
		s4 := repackScalesF16ToRow4ForTest(s16, N, nGroups)
		dst := make([]float32, N)
		sbuf := make([]float32, nGroups)
		bytesPerMat := int64(len(canon) + len(s16)*2)

		b.Run(fmt.Sprintf("%s/canonical_f16_1t", sh.name), func(b *testing.B) {
			b.SetBytes(bytesPerMat)
			for b.Loop() {
				for r := 0; r < N; r++ {
					dst[r] = dotW4A8FoldF16RowAVX2(&act[0], &canon[r*bpr], &s16[r*nGroups], nGroups, &sbuf[0])
				}
			}
		})
		b.Run(fmt.Sprintf("%s/row4_f16_1t", sh.name), func(b *testing.B) {
			b.SetBytes(bytesPerMat)
			for b.Loop() {
				for q := 0; q < N/4; q++ {
					dotW4A8Row4FoldF16AVX2(&act[0], &row4[q*4*bpr], &s4[q*4*nGroups], &dst[q*4], nGroups)
				}
			}
		})
		nw := runtime.GOMAXPROCS(0)
		b.Run(fmt.Sprintf("%s/canonical_f16_p%d", sh.name, nw), func(b *testing.B) {
			b.SetBytes(bytesPerMat)
			sbufs := make([][]float32, nw)
			for w := range sbufs {
				sbufs[w] = make([]float32, nGroups)
			}
			for b.Loop() {
				var wg sync.WaitGroup
				wg.Add(nw)
				for w := 0; w < nw; w++ {
					j0 := w * N / nw
					j1 := (w + 1) * N / nw
					sb := sbufs[w]
					go func() {
						defer wg.Done()
						for r := j0; r < j1; r++ {
							dst[r] = dotW4A8FoldF16RowAVX2(&act[0], &canon[r*bpr], &s16[r*nGroups], nGroups, &sb[0])
						}
					}()
				}
				wg.Wait()
			}
		})
		b.Run(fmt.Sprintf("%s/row4_f16_p%d", sh.name, nw), func(b *testing.B) {
			b.SetBytes(bytesPerMat)
			nQuads := N / 4
			for b.Loop() {
				var wg sync.WaitGroup
				wg.Add(nw)
				for w := 0; w < nw; w++ {
					q0 := w * nQuads / nw
					q1 := (w + 1) * nQuads / nw
					go func() {
						defer wg.Done()
						for q := q0; q < q1; q++ {
							dotW4A8Row4FoldF16AVX2(&act[0], &row4[q*4*bpr], &s4[q*4*nGroups], &dst[q*4], nGroups)
						}
					}()
				}
				wg.Wait()
			}
		})
	}
}
